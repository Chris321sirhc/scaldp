#!/usr/bin/env python3
"""Extract the 10-28 brief's content contract, without HTML/CSS dependencies.

Usage: python scripts/results/extract_brief_elements.py INPUT.html OUTPUT.json
Import assert_brief_parity(actual_html, fixture) in later section acceptance tests.
Only cells explicitly marked declared-status or styled vc-pending are exempt;
other cells in the same table still have to match.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from typing import Iterator

SCHEMA = 'results-brief-elements/v1'
VOID = {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'param', 'source', 'track', 'wbr'}
HEADINGS = {'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'summary'}


@dataclass
class Node:
    tag: str
    attrs: dict[str, str | None] = field(default_factory=dict)
    children: list = field(default_factory=list)

    def walk(self) -> Iterator['Node']:
        yield self
        for child in self.children:
            if isinstance(child, Node):
                yield from child.walk()

    def text(self) -> str:
        # SVG axes and titles are media metadata, not cell/heading prose.
        if self.tag in {'svg', 'script', 'style'}:
            return ''
        if self.tag == 'br':
            return ' '
        return ''.join(child.text() if isinstance(child, Node) else child for child in self.children)


class Document(HTMLParser):
    def __init__(self, source: str):
        super().__init__(convert_charrefs=True)
        self.root = Node('document')
        self.stack = [self.root]
        self.feed(source)
        self.close()

    def handle_starttag(self, tag, attrs):
        node = Node(tag, dict(attrs))
        self.stack[-1].children.append(node)
        if tag not in VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                break

    def handle_data(self, text):
        self.stack[-1].children.append(text)


def normalized(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip()


def _declared(node: Node) -> bool:
    return (node.attrs.get('data-parity') == 'declared-status'
            or node.tag in {'td', 'th'} and 'vc-pending' in (node.attrs.get('class') or '').split())


def _table_rows(node: Node) -> Iterator[Node]:
    """Nested tables own their rows; do not count their cells twice."""
    for child in node.children:
        if not isinstance(child, Node) or child.tag == 'table':
            continue
        if child.tag == 'tr':
            yield child
        else:
            yield from _table_rows(child)


def extract_elements(source: str) -> dict:
    nodes = list(Document(source).root.walk())
    result = {'schema_version': SCHEMA, 'section_ids': [], 'headings': [], 'tables': [], 'media': []}
    for node in nodes:
        if node.attrs.get('id') and node.tag in {'section', 'article', 'a', *HEADINGS}:
            result['section_ids'].append(node.attrs['id'])
        if node.tag in HEADINGS:
            entry = {'tag': node.tag, 'text': normalized(node.text())}
            if _declared(node):
                entry['tagged'] = 'declared-status'
            result['headings'].append(entry)
        if node.tag == 'table':
            rows = []
            for row in _table_rows(node):
                cells = []
                for cell in row.children:
                    if not isinstance(cell, Node) or cell.tag not in {'td', 'th'}:
                        continue
                    entry = {'tag': cell.tag, 'text': normalized(cell.text())}
                    for attr in ('colspan', 'rowspan'):
                        if cell.attrs.get(attr):
                            entry[attr] = cell.attrs[attr]
                    if _declared(cell):
                        entry['tagged'] = 'declared-status'
                    cells.append(entry)
                rows.append(cells)
            result['tables'].append({'rows': rows})
        media_attrs = {'img': 'src', 'video': 'src', 'audio': 'src', 'source': 'src',
                       'track': 'src', 'iframe': 'src', 'embed': 'src', 'object': 'data',
                       'image': 'href', 'use': 'href'}
        if node.tag in media_attrs:
            attr = media_attrs[node.tag]
            ref = node.attrs.get(attr) or node.attrs.get('xlink:href')
            if ref:
                result['media'].append({'tag': node.tag, 'attribute': attr, 'reference': ref})
        if node.tag == 'video' and node.attrs.get('poster'):
            result['media'].append({'tag': 'video', 'attribute': 'poster', 'reference': node.attrs['poster']})
        if node.tag == 'svg' and node.attrs.get('role') == 'img':
            titles = [normalized(child.text()) for child in node.walk() if child.tag == 'title']
            result['media'].append({'tag': 'svg', 'aria_label': node.attrs.get('aria-label'), 'titles': titles})
    return result


def _table_matches(expected, actual):
    if len(expected['rows']) != len(actual['rows']):
        return False
    for erow, arow in zip(expected['rows'], actual['rows']):
        if len(erow) != len(arow):
            return False
        for ecell, acell in zip(erow, arow):
            if ecell.get('tagged') == 'declared-status':
                continue
            if {k: v for k, v in ecell.items() if k != 'tagged'} != {k: v for k, v in acell.items() if k != 'tagged'}:
                return False
    return True


def assert_brief_parity(actual_html: str, expected: dict) -> None:
    """Every baseline element must occur, with multiplicity; new appendix content may occur."""
    if expected.get('schema_version') != SCHEMA:
        raise ValueError(f'expected {SCHEMA}')
    actual = extract_elements(actual_html)
    for category in ('section_ids', 'headings', 'media'):
        def tokens(items):
            return Counter(json.dumps(item, sort_keys=True, ensure_ascii=False) for item in items
                           if not isinstance(item, dict) or item.get('tagged') != 'declared-status')
        missing = tokens(expected[category]) - tokens(actual[category])
        assert not missing, f'{category}: missing or changed elements: {list(missing.items())[:3]}'
    remaining = list(actual['tables'])
    for index, table in enumerate(expected['tables']):
        found = next((i for i, candidate in enumerate(remaining) if _table_matches(table, candidate)), None)
        assert found is not None, f'tables: missing or changed table {index}'
        remaining.pop(found)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args(argv)
    extracted = extract_elements(args.input.read_text(encoding='utf-8'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(extracted, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
