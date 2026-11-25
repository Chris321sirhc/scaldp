#!/usr/bin/env python3
"""Check declared concern boundaries without importing torch or simulator code.

The AST check follows imports and local aliases of declared actor/trainer/adapter
roles. It cannot infer arbitrary Python object identities; dynamic access to a
known role requires a reviewed exception. Exceptions bind to exact source, not
line numbers, so edits cannot silently inherit approval. SCCs include lazy imports.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import importlib.util
import subprocess
import tempfile
from pathlib import Path

SECTIONS = ('Scope:', 'Non-goals:', 'Shapes:', 'Dtype/device:', 'RNG:', 'Gradients:', 'State identity:', 'Configuration:')
ROLES = {'actor', 'reference', 'reference_actor', 'trainer', 'adapter', 'policy', 'encoder', 'critic'}
MUTATORS = {'copy_', 'fill_', 'zero_', 'add_', 'mul_', 'requires_grad_'}


def within(name, prefix):
    return name == prefix or name.startswith(prefix + '.')


def scope_at(tree, node):
    parents = sorted((n.lineno, n.name) for n in ast.walk(tree)
                     if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                     and n is not node and n.lineno <= node.lineno <= n.end_lineno)
    return '.'.join(name for _, name in parents) or '<module>'


def dependency_edges(tree, module, is_package, manifest):
    """Yield static and concrete lazy targets, plus unresolved computed calls.

    Registry dispatch is checked against a finite reviewed roster. Its generic
    resolvers remain exact callsite obligations, never general dynamic waivers.
    TYPE_CHECKING edges remain in the structural graph.
    """
    imported = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for local, target in import_targets(node, module, is_package):
                imported[local] = (local if isinstance(node, ast.Import)
                                   and not any(a.asname == local for a in node.names) else target)
                yield node, target, 'static'
    def name(node):
        if isinstance(node, ast.Name): return imported.get(node.id, node.id)
        if isinstance(node, ast.Attribute): return name(node.value) + '.' + node.attr
        return ''
    for _ in range(3):
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and name(node.value):
                        imported[target.id] = name(node.value)
    def literal(node):
        return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call): continue
        call = name(node.func)
        is_load = call in ('importlib.import_module', '__import__', 'builtins.__import__')
        is_symbol = call.rsplit('.', 1)[-1] == 'SymbolRef'
        is_ref = module == 'scaldp.runs.family_registry' and call == '_ref' or call == 'scaldp.runs.family_registry._ref'
        if not (is_load or is_symbol or is_ref): continue
        target = literal(node.args[0]) if node.args else None
        if is_symbol:
            target = target or next((literal(k.value) for k in node.keywords if k.arg == 'module'), None)
            symbol = literal(node.args[1]) if len(node.args) > 1 else next((literal(k.value) for k in node.keywords if k.arg == 'name'), None)
            target = target + '.' + symbol if target and symbol else None
        if target and is_load and target.startswith('.'):
            package = literal(node.args[1]) if len(node.args) > 1 else next(
                (literal(k.value) for k in node.keywords if k.arg == 'package'), None)
            try:
                target = importlib.util.resolve_name(target, package) if package else None
            except (ImportError, ValueError):
                target = None
        if target:
            yield node, target, 'dynamic'
        else:
            yield node, None, 'unresolved'
    if module == 'scaldp.runs.launch':
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'TRAINING_FAMILIES' for t in node.targets):
                if isinstance(node.value, ast.Dict):
                    for value in node.value.values:
                        if literal(value): yield value, literal(value), 'dynamic'
    # Registry tuples also feed _ref via local variables. Only this module's
    # documented dotted literals are rows; eval.spec._ref constructs FileRefs.
    if module == 'scaldp.runs.family_registry':
        # Explicit historical pickle stamps are metadata, never registry imports.
        stamps = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
                  and all(isinstance(t, ast.Attribute) and t.attr == '__module__' for t in n.targets)
                  and isinstance(n.value, ast.Constant)
                  and manifest.get('module_object_aliases', {}).get(n.value.value, {}).get('owner') == module}
        for node in ast.walk(tree):
            if id(node) in stamps:
                continue
            value = literal(node)
            if value and '.' in value and all(p.isidentifier() for p in value.split('.')):
                yield node, value, 'registry-row'


def module_name(path):
    name = path.with_suffix('').as_posix().replace('/', '.')
    if name.startswith(('src.scaldp.', 'src.trudi.', 'src.eval.')):
        name = name.removeprefix('src.')
    return name.removesuffix('.__init__')


def import_targets(node, module, is_package):
    if isinstance(node, ast.Import):
        return [(a.asname or a.name.split('.')[0], a.name) for a in node.names]
    parts = module.split('.') if is_package else module.split('.')[:-1]
    if node.level:
        base = parts[:len(parts) - node.level + 1]
        prefix = '.'.join(base + ([node.module] if node.module else []))
    else:
        prefix = node.module or ''
    return [(a.asname or a.name, prefix + '.' + a.name) for a in node.names]


def strongly_connected(graph):
    index, low, stack, active, result = {}, {}, [], set(), []
    def visit(v):
        index[v] = low[v] = len(index)
        stack.append(v); active.add(v)
        for w in sorted(graph.get(v, ())):
            if w not in index:
                visit(w); low[v] = min(low[v], low[w])
            elif w in active:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            group = []
            while True:
                w = stack.pop(); active.remove(w); group.append(w)
                if w == v: break
            if len(group) > 1: result.append(sorted(group))
    for v in sorted(graph):
        if v not in index: visit(v)
    return sorted(result)


def inheritance_findings(root, modules, sources, emit, manifest):
    """Resolve repository bases and declared hooks across lazy/relative imports.

    External bases have no source in this scan; their explicit hook contracts
    live in external_hooks. Constructors are normal extension points. A pass
    does not claim to inspect the implementation of unavailable dependencies.
    """
    classes, local_imports = {}, {}
    for module,path in modules.items():
        tree = ast.parse(sources[path])
        imported = {}
        for n in ast.walk(tree):
            if isinstance(n,(ast.Import,ast.ImportFrom)):
                imported.update(import_targets(n,module,path.name == '__init__.py'))
        local_imports[module] = imported
        for n in ast.walk(tree):
            if isinstance(n,ast.ClassDef):classes[module+'.'+n.name] = (module,path,n)
    def spelling(node):
        if isinstance(node,ast.Name):return node.id
        if isinstance(node,ast.Attribute):return spelling(node.value)+'.'+node.attr
        if isinstance(node,ast.Subscript):return spelling(node.value)
        return ''
    def resolve(module,node):
        name=spelling(node); head,_,tail=name.partition('.')
        if head in local_imports[module]:
            target=local_imports[module][head]+('.'+tail if tail else '')
        else:target=module+'.'+name
        # Follow explicit class re-exports too.
        visited=set()
        while target not in classes and target not in visited:
            visited.add(target)
            owner,_,symbol=target.rpartition('.')
            candidate=local_imports.get(owner,{}).get(symbol)
            if not candidate:break
            target=candidate
        return target
    def hooks(module,node):
        found={'__init__'}
        for n in node.body:
            if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='__hooks__' for t in n.targets):
                try:found.update(ast.literal_eval(n.value))
                except (ValueError,TypeError):pass
            if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)):
                decorators=[spelling(d) for d in n.decorator_list]
                doc=ast.get_docstring(n) or ''
                if 'abstractmethod' in decorators or any(d.endswith('.abstractmethod') for d in decorators) or doc.startswith('Hook:'):
                    found.add(n.name)
        return found
    def inherited(target,seen):
        if target in seen:return {},set(),0
        if target not in classes:
            return {},set(manifest.get('external_hooks',{}).get(target,[])),0
        seen=seen|{target};module,path,node=classes[target]
        methods={};allowed=hooks(module,node);depth=0
        for base in node.bases:
            target_base=resolve(module,base)
            prior,base_hooks,base_depth=inherited(target_base,seen)
            methods.update(prior);allowed.update(base_hooks)
            if target_base in classes:depth=max(depth,base_depth+1)
        methods.update({n.name:n for n in node.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))})
        return methods,allowed,depth
    for target,(module,path,node) in classes.items():
        bases=[resolve(module,b) for b in node.bases]
        if any(b in {'typing.Protocol','typing_extensions.Protocol'} for b in bases):continue
        for base in bases:
            methods,allowed,depth=inherited(base,{target})
            for method in node.body:
                if isinstance(method,(ast.FunctionDef,ast.AsyncFunctionDef)) and method.name in methods and method.name not in allowed:
                    emit(path,method,'non-hook-override',f'{target}.{method.name} overrides {base}; declare a real base hook or compose')
            if base in classes and depth>=1:
                emit(path,node,'inheritance-depth',f'{target} extends a local subclass; compose independent variants')


def inspect(root, manifest):
    """Scan populated worktree source, or the common checkout's nested source.

    The virtual root contains symlinks only. No source is copied or modified.
    Missing required nested source fails rather than silently dropping a lane.
    """
    nested = manifest.get('nested_source')
    if not nested or (root / nested / 'src').is_dir():
        return _inspect(root, manifest)
    result = subprocess.run(['git', '-C', str(root), 'rev-parse', '--git-common-dir'],
                            capture_output=True, text=True)
    common = Path(result.stdout.strip()) if result.returncode == 0 else None
    if common is not None and not common.is_absolute():
        common = (root / common).resolve()
    source = common.parent / nested if common is not None else None
    if source is None or not (source / 'src').is_dir():
        return [dict(path=nested, line=1, rule='missing-source', detail='populate pinned source or run from the populated offline image',
                     key='missing-source:' + nested, occurrences=1, scopes=['<module>'])]
    with tempfile.TemporaryDirectory(prefix='concern-scan-') as temporary:
        virtual = Path(temporary)
        for child in root.iterdir():
            (virtual / child.name).symlink_to(source if child.name == nested else child.resolve(), target_is_directory=child.is_dir())
        return _inspect(virtual, manifest)


def _inspect(root, manifest):
    findings, graph, sources = [], {}, {}
    sites = {}
    paths = sorted({p for pattern in manifest['scan'] for p in root.glob(pattern) if p.is_file()})
    modules = {module_name(p.relative_to(root)): p for p in paths}
    aliases = {k: v for k, v in manifest.get('compatibility', {}).items()}
    object_aliases = manifest.get('module_object_aliases', {})

    def implementation(target):
        seen = set()
        while target not in seen:
            seen.add(target)
            alias = next((name for name in object_aliases if within(target, name)), None)
            if alias is None:
                break
            target = object_aliases[alias]['owner'] + target[len(alias):]
        return target
    contract = manifest.get('target_contract', {})
    final = contract if contract.get('enabled') and contract.get('activation_package') == 'R9' else {}
    rules = manifest.get('dependencies', []) + final.get('rules', [])
    typed_edges = set()
    def emit(path, node, rule, detail):
        rel = path.relative_to(root).as_posix()
        source = ast.get_source_segment(sources[path], node) or detail
        digest = hashlib.sha256(source.encode()).hexdigest()
        old_path = next((alias.replace('.', '/') + '.py' for alias, cfg in {**aliases, **manifest.get('migrations', {})}.items()
                         if cfg.get('owner') == module_name(Path(rel))), manifest.get('namespace_moves', {}).get(module_name(Path(rel)), rel))
        key = f'{old_path}:{rule}:{digest}'
        line = getattr(node, 'lineno', 1)
        scopes = []
        for enclosing in ast.walk(ast.parse(sources[path])):
            if isinstance(enclosing, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and enclosing is not node and enclosing.lineno <= line <= enclosing.end_lineno:
                scopes.append((enclosing.lineno, enclosing.name))
        scope = '.'.join(name for _, name in sorted(scopes)) or '<module>'
        sites.setdefault(key, set()).add((line, scope))
        findings.append(dict(path=rel, line=line, rule=rule, detail=detail, key=key))
    for module, path in modules.items():
        source = sources[path] = path.read_text()
        tree = ast.parse(source, filename=str(path))
        definitions = [(n.lineno, n.end_lineno, n.name) for n in ast.walk(tree)
                       if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
        type_ranges = [(n.lineno, n.end_lineno) for n in ast.walk(tree) if isinstance(n, ast.If)
                       and (isinstance(n.test, ast.Name) and n.test.id == 'TYPE_CHECKING'
                            or isinstance(n.test, ast.Attribute) and n.test.attr == 'TYPE_CHECKING')]
        graph[module] = set()
        rel = path.relative_to(root).as_posix()
        if final and module.startswith('scaldp.') and module.split('.')[1] not in final.get('allow_concerns', {}):
            emit(path, tree, 'unknown-concern', module)
        if module in object_aliases:
            # Only this reviewed delegate body bypasses concern checks. Its real
            # implementation is scanned independently; changed bodies fail closed.
            body = ast.Module(body=tree.body[1:] if ast.get_docstring(tree) else tree.body, type_ignores=[])
            digest = hashlib.sha256(ast.dump(body, include_attributes=False).encode()).hexdigest()
            if digest != object_aliases[module]['body_ast']:
                emit(path, tree, 'alias-implementation', module)
            graph[module].add(object_aliases[module]['owner'])
            continue
        documentation_path = Path(manifest.get('documentation_origins', {}).get(module, rel))
        if any(documentation_path.match(p) for p in manifest.get('documented', [])) and not (module in aliases and 'alias' in aliases[module]['obligations']):
            doc = ast.get_docstring(tree) or ''
            for section in SECTIONS:
                if section not in doc: emit(path, tree, 'docstring', section)
            if not any(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '__all__' for t in n.targets) for n in tree.body):
                emit(path, tree, 'exports', '__all__ required')
        if module in aliases and 'alias' in aliases[module]['obligations']:
            if aliases[module].get('marker_required'):
                marker = ast.get_docstring(tree) or ''
                if not (marker.startswith('Compatibility forwarder. Logic lives in ') and
                        'Kept because: ' in marker and marker.endswith('Do not edit or patch this module.')):
                    emit(path, tree, 'forwarder-marker', module)
            for n in tree.body:
                ok = isinstance(n, (ast.Import, ast.ImportFrom)) or (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))
                if isinstance(n, ast.Assign):
                    ok = all(isinstance(t, ast.Name) and t.id == '__all__' for t in n.targets) and isinstance(n.value, (ast.List, ast.Tuple)) and all(isinstance(x, ast.Constant) for x in n.value.elts)
                if isinstance(n, ast.If) and 'cli-delegate' in aliases[module]['obligations']:
                    # Only the historical command dispatch is allowed; an arbitrary
                    # main block must not become an implementation escape hatch.
                    dispatch = ast.parse('if __name__ == "__main__":\n    raise SystemExit(main(sys.argv))').body[0]
                    ok = ast.dump(n, include_attributes=False) == ast.dump(dispatch, include_attributes=False)
                    exact = {'trudi.registry': 'main', 'trudi.runs.lambda_sweep': '_main'}.get(module)
                    if exact:
                        zero = ast.parse(f'if __name__ == "__main__":\n    raise SystemExit({exact}())').body[0]
                        ok = ast.dump(n, include_attributes=False) == ast.dump(zero, include_attributes=False)
                if not ok: emit(path, n, 'alias-implementation', module)
        bindings = {name: name for name in ROLES}
        bindings.update(manifest.get('parameter_roles', {}).get(rel, {}))
        imports = {}
        def chain(n):
            if isinstance(n, ast.Name): return bindings.get(n.id, imports.get(n.id, n.id))
            if isinstance(n, ast.Attribute): return chain(n.value) + '.' + n.attr
            if isinstance(n, ast.Call): return chain(n.func) + '()'
            return ''
        def foreign(n):
            parts = chain(n).replace('()', '').split('.')
            return any(x in ROLES for x in parts) and not (parts[0] == 'self' and len(parts) == 1)
        # Resolve import aliases and role aliases to a fixed point, including lazy imports.
        for n in ast.walk(tree):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                for local, target in import_targets(n, module, path.name == '__init__.py'):
                    imports[local] = target
                    if target.startswith(('trudi.', 'scaldp.', 'eval.')) and module.startswith('unitree_rl_mjlab.'):
                        emit(path, n, 'nested-reverse-import', target)
                    for alias, cfg in aliases.items():
                        if target == alias or target.startswith(alias + '.'):
                            if module != alias and rel not in cfg.get('historical_tests', []): emit(path, n, 'alias-dependency', alias)
        for n, target, kind in dependency_edges(tree, module, path.name == '__init__.py', manifest):
            scope = '.'.join(name for start, end, name in sorted(definitions)
                             if start < n.lineno <= end) or '<module>'
            type_only = any(start < n.lineno <= end for start, end in type_ranges)
            if kind == 'unresolved':
                expression = ast.get_source_segment(sources[path], n)
                enclosing = next((parent for parent in ast.walk(tree)
                                  if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef))
                                  and parent.name == scope.split('.')[-1]
                                  and parent.lineno <= n.lineno <= parent.end_lineno), None)
                scope_digest = hashlib.sha256(ast.dump(enclosing, include_attributes=False).encode()).hexdigest() if enclosing else None
                reviewed = any(item['source'] == module and item['scope'] == scope
                               and item['expression'] == expression
                               and item.get('scope_ast') == scope_digest
                               for item in final.get('dynamic_callsites', []))
                if final and module.startswith('scaldp.') and not reviewed:
                    emit(path, n, 'unresolved-dynamic', expression or 'computed import target')
                continue
            if kind != 'static' and not final:
                continue
            if kind == 'registry-row':
                if any(row['path'] == rel and row['value'] == target for row in manifest.get('recorded_strings', [])):
                    continue
                if target not in final.get('registry_rows', []):
                    emit(path, n, 'dependency', target)
            owner = target
            while owner and owner not in modules: owner = owner.rpartition('.')[0]
            if owner and owner != module:
                graph[module].add(owner)
                if type_only:
                    typed_edges.add((module, owner))
            if kind in ('registry-row', 'dynamic') and module == 'scaldp.runs.family_registry' and target in final.get('registry_rows', []):
                # Concrete reviewed navigation edges still enter the SCC graph.
                continue
            # Historical registry strings stay byte-identical. Every other
            # import through an exact alias obeys the implementation owner's rules.
            target = implementation(target)
            owner = target
            while owner and owner not in modules: owner = owner.rpartition('.')[0]
            if owner and owner != module:
                graph[module].add(owner)
                if type_only:
                    typed_edges.add((module, owner))
            for rule in final.get('contract_consumers', []):
                if within(target, rule['target']) and module != rule['target'] and module not in rule['sources'] and module.startswith('scaldp.'):
                    emit(path, n, 'dependency', target)
            for rule in final.get('scoped_imports', []):
                if module == rule['from'] and within(target, rule['target']) and scope not in rule['scopes']:
                    emit(path, n, 'dependency', target)
            for rule in final.get('external_imports', []):
                if within(module, rule['from']) and not target.startswith('scaldp.') and target.split('.')[0] not in rule['allow']:
                    emit(path, n, 'dependency', target)
            allowed = any(item['source'] == module and target in item['targets']
                          and scope in item['scopes']
                          and ('type_only_scopes' not in item or type_only == (scope in item['type_only_scopes']))
                          for item in final.get('carve_outs', []))
            if allowed: continue
            for rule in final.get('pure_imports', []):
                if within(module, rule['from']) and within(target, rule['target']) and not within(target, rule['from']):
                    if not any(within(target, prefix) for prefix in rule['allow']):
                        emit(path, n, 'dependency', target)
            if final and target.startswith('scaldp.') and target.split('.')[1] not in final.get('allow_concerns', {}):
                emit(path, n, 'dependency', target)
            for rule in rules:
                if within(module, rule['from']) and any(within(target, prefix) for prefix in rule['deny']):
                    emit(path, n, 'dependency', target)
        if final and module == 'scaldp.runs.launch':
            for n in ast.walk(tree):
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'TRAINING_FAMILIES' for t in n.targets):
                    try:
                        families = ast.literal_eval(n.value)
                    except (ValueError, TypeError):
                        families = None
                    if families != final.get('training_families'):
                        emit(path, n, 'unresolved-dynamic', 'TRAINING_FAMILIES differs from reviewed finite dispatch')
        if final and path.name == '__init__.py' and module.startswith('scaldp'):
            # Literal metadata and local dictionary registrations are inert.
            # Calling a runtime factory or mutating sys.path is not.
            tables = {t.id for item in tree.body if isinstance(item, (ast.Assign, ast.AnnAssign))
                      for t in (item.targets if isinstance(item, ast.Assign) else [item.target])
                      if isinstance(t, ast.Name) and isinstance(item.value, ast.Dict)}
            metadata_functions = {item.name for item in tree.body if isinstance(item, ast.FunctionDef)
                                  and item.body and all(isinstance(stmt, ast.Assign)
                                      and all(isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name)
                                              and t.value.id in tables for t in stmt.targets)
                                      and not any(isinstance(x, ast.Call) for x in ast.walk(stmt.value))
                                      for stmt in item.body)}
            for n in tree.body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
                    continue
                for call in ast.walk(n):
                    if isinstance(call, ast.Call):
                        if isinstance(call.func, ast.Name):
                            if call.func.id in metadata_functions:
                                continue
                            if call.func.id in {'frozenset', 'tuple', 'list', 'set', 'dict'}:
                                try:
                                    for arg in call.args: ast.literal_eval(arg)
                                    for keyword in call.keywords: ast.literal_eval(keyword.value)
                                except (ValueError, TypeError):
                                    pass
                                else:
                                    continue
                        emit(path, call, 'initializer-effect', 'canonical initializer executes a call')
        for _ in range(3):
            for n in ast.walk(tree):
                if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
                    targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                    if foreign(n.value):
                        for t in targets:
                            if isinstance(t, ast.Name): bindings[t.id] = chain(n.value)
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and all(part.isidentifier() for part in n.value.split('.')) and not any(r['path'] == rel and r['value'] == n.value for r in manifest.get('recorded_strings', [])):
                for alias, cfg in aliases.items():
                    if (n.value == alias or n.value.startswith(alias + '.')) and rel not in cfg.get('historical_tests', []):
                        emit(path, n, 'alias-dependency', n.value)
            if isinstance(n, ast.Call):
                f = n.func
                if isinstance(f, ast.Name) and foreign(f) and chain(f).rsplit('.', 1)[-1].startswith('_'):
                    emit(path, n, 'foreign-private-call', chain(f))
                if isinstance(f, ast.Attribute) and foreign(f.value):
                    if f.attr.startswith('_') and not f.attr.startswith('__') and module not in manifest.get('implementation_owners', []): emit(path, n, 'foreign-private-call', chain(f))
                    if f.attr in MUTATORS and f.attr not in manifest.get('capabilities', []): emit(path, n, 'foreign-mutation', chain(f))
                name = chain(f)
                if name in {'setattr', 'delattr', 'getattr', 'hasattr'} and n.args and foreign(n.args[0]):
                    attr = n.args[1] if len(n.args) > 1 else None
                    if name in {'setattr', 'delattr'} or not isinstance(attr, ast.Constant) or (isinstance(attr.value, str) and attr.value.startswith('_')):
                        emit(path, n, 'dynamic-access', name)
                if ('patch' in name.split('.') or name.endswith('patch.object')) and n.args and (foreign(n.args[0]) or any(isinstance(a, ast.Constant) and isinstance(a.value, str) and ('trudi.' in a.value or 'scaldp.' in a.value or 'actor.' in a.value) for a in n.args)):
                    emit(path, n, 'patch', name)
            if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
                targets = n.targets if isinstance(n, (ast.Assign, ast.Delete)) else [n.target]
                for t in targets:
                    if isinstance(t, ast.Attribute) and (foreign(t.value) or chain(t.value).startswith(('trudi.', 'scaldp.', 'eval.'))): emit(path, n, 'foreign-mutation', chain(t))
                    if isinstance(t, ast.Subscript) and foreign(t.value) and '__dict__' in chain(t.value):
                        emit(path, n, 'foreign-mutation', chain(t.value))
            if isinstance(n, ast.Attribute) and foreign(n.value):
                parts = chain(n).split('.')
                if 'forward_score' in parts and parts[-1] != 'forward_score': emit(path, n, 'hierarchy', chain(n))
                elif n.attr in {'forward_score', 'backward_score', 'cnn'} or (n.attr == 'support' and 'critic' in parts): emit(path, n, 'hierarchy', chain(n))
    for pattern in manifest.get('test_scan', []):
        for path in sorted(root.glob(pattern)):
            sources[path] = path.read_text()
            tree = ast.parse(sources[path])
            module = module_name(path.relative_to(root))
            rel = path.relative_to(root).as_posix()
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    for _, target in import_targets(node, module, path.name == '__init__.py'):
                        for alias, cfg in aliases.items():
                            if (target == alias or target.startswith(alias + '.')) and rel not in cfg.get('historical_tests', []):
                                emit(path, node, 'alias-dependency', alias)
    alias_findings(root, sources, emit, manifest)
    inheritance_findings(root, modules, sources, emit, manifest)
    historical_owners = {owner: alias for alias, cfg in {**aliases, **manifest.get('migrations', {})}.items() if 'owner' in cfg
                         for owner in ([cfg['owner']] + cfg.get('split_owners', []))}
    for group in strongly_connected(graph):
        detail = ' -> '.join(group)
        # Declared moves/splits keep the reviewed SCC's owner fingerprint. New
        # members still change it. A pinned exact reduction may retain its old key;
        # arbitrary subsets and new cycles remain distinct.
        identity = ' -> '.join(sorted({historical_owners.get(name, name) for name in group}))
        cycle_key = 'cycle:' + hashlib.sha256(identity.encode()).hexdigest()
        for reduction in manifest.get('cycle_reductions', []):
            if identity.split(' -> ') == reduction['members']:
                cycle_key = reduction['reference_key']
        findings.append(dict(path='<imports>', line=1, rule='cycle', detail=detail,
                             key=cycle_key, type_only_edges=[list(edge) for edge in sorted(typed_edges)
                                                           if edge[0] in group and edge[1] in group]))
    # Deduplicate identical AST diagnostics but retain exact source keys.
    unique = list({f['key']: f for f in findings}.values())
    for finding in unique:
        callsites = sites.get(finding['key'], {(1, '<imports>')})
        finding['occurrences'] = len(callsites)
        finding['scopes'] = sorted(scope for _, scope in callsites)
    return unique


def alias_findings(root, sources, emit, manifest):
    """Check imports and patch targets even in clients outside the implementation scan.

    Historical tests may load aliases; they may never patch them. Literal targets
    and imported module bindings are checked. Computed imports/targets are outside
    this static proof and must be documented by the package report.
    """
    aliases = dict(manifest.get('compatibility', {}))
    aliases.update({k: {} for k in manifest.get('migrations', {}) if k.startswith('trudi.')})
    def alias_for(target):
        return next((a for a in aliases if target == a or target.startswith(a + '.')), None)
    for pattern in manifest.get('alias_scan', manifest.get('test_scan', [])):
        for path in sorted(root.glob(pattern)):
            if not path.is_file():
                continue
            sources[path] = path.read_text()
            tree = ast.parse(sources[path])
            rel = path.relative_to(root).as_posix()
            module = module_name(Path(rel))
            if module in aliases:
                continue
            imported = {}
            for n in ast.walk(tree):
                if isinstance(n, (ast.Import, ast.ImportFrom)):
                    for local, target in import_targets(n, module, path.name == '__init__.py'):
                        imported[local] = target
                        if isinstance(n, ast.Import) and not any(a.asname == local for a in n.names):
                            imported[local] = local
                        alias = alias_for(target)
                        if alias and rel not in aliases[alias].get('historical_tests', []):
                            emit(path, n, 'alias-dependency', alias)
            def name(n):
                if isinstance(n, ast.Name):
                    return imported.get(n.id, n.id)
                if isinstance(n, ast.Attribute):
                    return name(n.value) + '.' + n.attr
                return ''
            # Follow simple local renamings of imported modules as well.
            for _ in range(3):
                for n in ast.walk(tree):
                    if isinstance(n, ast.Assign) and alias_for(name(n.value)):
                        for t in n.targets:
                            if isinstance(t, ast.Name):
                                imported[t.id] = name(n.value)
            for n in ast.walk(tree):
                if isinstance(n, ast.Call):
                    call = name(n.func)
                    parts = call.split('.')
                    is_patch = 'patch' in parts or call.endswith('patch.object')
                    is_setattr = parts[-1] in ('setattr', 'delattr')
                    is_load = parts[-1] in ('import_module', '__import__')
                    if n.args and (is_patch or is_setattr or is_load):
                        first = n.args[0]
                        target = first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else name(first)
                        alias = alias_for(target)
                        if alias and (not is_load or rel not in aliases[alias].get('historical_tests', [])):
                            emit(path, n, 'alias-patch' if not is_load else 'alias-dependency', target)
                if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
                    targets = n.targets if isinstance(n, (ast.Assign, ast.Delete)) else [n.target]
                    for target in targets:
                        if isinstance(target, ast.Attribute) and alias_for(name(target.value)):
                            emit(path, n, 'alias-patch', name(target))


def check(root, manifest):
    findings = inspect(root, manifest)
    exceptions = manifest.get('exceptions', [])
    keys = {f['key'] for f in findings}
    allowed = {e['key'] for e in exceptions}
    reference = set(manifest.get('reference_exception_keys', []))
    errors = [f for f in findings if f['key'] not in allowed]
    target = manifest.get('target_contract')
    if target is not None:
        if target.get('activation_package') != 'R9':
            errors.append(dict(path='<manifest>', line=1, rule='invalid-activation-package', detail='target_contract requires R9'))
        if manifest.get('enforcement_package') == 'R9' and target.get('enabled') is not True:
            errors.append(dict(path='<manifest>', line=1, rule='disabled-final-rules', detail='R9 requires enabled target_contract'))
    actual = {f['key']: f for f in findings}
    reductions = manifest.get('cycle_reductions', [])
    reduction_keys = [item.get('reference_key') for item in reductions]
    if len(set(reduction_keys)) != len(reduction_keys):
        errors.append(dict(path='<manifest>', line=1, rule='duplicate-cycle-reduction', detail='duplicate reference key'))
    for reduction in reductions:
        original = next((e for e in exceptions if e['key'] == reduction.get('reference_key')
                         and e['rule'] == 'cycle'), None)
        members = reduction.get('members', [])
        if (original is None or not reduction.get('reason') or members != sorted(set(members))
                or not set(members) < set(original['detail'].split(' -> '))):
            errors.append(dict(path='<manifest>', line=1, rule='invalid-cycle-reduction',
                               detail=str(reduction.get('reference_key'))))
    for e in exceptions:
        if e['key'] not in reference:
            errors.append(dict(path='<manifest>', line=1, rule='unreviewed-exception', detail=e['key']))
        if not e.get('reason') or not e.get('remove_by') or not e.get('package'):
            errors.append(dict(path='<manifest>', line=1, rule='invalid-exception', detail=e['key']))
        if e['key'] in actual and (e.get('occurrences') != actual[e['key']]['occurrences'] or e.get('scopes') != actual[e['key']]['scopes']):
            errors.append(dict(path='<manifest>', line=1, rule='changed-callsite', detail=e['key']))
        if e['key'] not in keys:
            errors.append(dict(path='<manifest>', line=1, rule='stale-exception', detail=e['key']))
    if len(allowed) != len(exceptions): errors.append(dict(path='<manifest>', line=1, rule='duplicate-exception', detail='duplicate key'))
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--manifest', type=Path, default=Path('configs/architecture/concerns.json'))
    args = p.parse_args()
    manifest = json.loads((args.root / args.manifest).read_text())
    errors = check(args.root, manifest)
    for e in errors: print(f"{e['path']}:{e['line']}: {e['rule']}: {e['detail']}")
    print(f"Concern boundaries: {len(errors)} errors, {len(manifest.get('exceptions', []))} reviewed exceptions")
    return bool(errors)

if __name__ == '__main__':
    raise SystemExit(main())
