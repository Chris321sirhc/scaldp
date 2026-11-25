(function () {
  // A #cell-… or #run-… link opens every enclosing <details> before scrolling.
  function openTo(id) {
    var el = id && document.getElementById(id);
    if (!el) return;
    // A cell of a non-default arm first switches its panel's selector to that arm.
    var pick = el.closest("[data-pick]");
    if (pick) { var radio = document.getElementById(pick.dataset.pick); if (radio) radio.checked = true; }
    for (var p = el; p; p = p.parentElement) if (p.tagName === "DETAILS") p.open = true;
    el.scrollIntoView({ block: "start" });
  }
  function fromHash() { openTo(decodeURIComponent(location.hash.slice(1))); }
  window.addEventListener("hashchange", fromHash);
  if (location.hash) fromHash();
  document.addEventListener("click", function (event) {
    var button = event.target.closest("button[data-open]");
    if (button) { var row = document.getElementById(button.dataset.open); row.hidden = !row.hidden; return; }
    var link = event.target.closest('a[href^="#"]');
    if (link) setTimeout(function () { openTo(link.getAttribute("href").slice(1)); }, 0);
  });
  // Chapter bar: anchors clear its height, and the chapter in view gets aria-current.
  var nav = document.querySelector("nav.chapters");
  if (!nav) return;
  function fit() { document.documentElement.style.setProperty("--navh", nav.offsetHeight + 12 + "px"); }
  fit();
  window.addEventListener("resize", fit);
  var links = Array.prototype.slice.call(nav.querySelectorAll("a"));
  var current = null;
  function mark() {
    var line = nav.getBoundingClientRect().bottom + 24, hit = null;
    links.forEach(function (a) {
      var section = document.getElementById(a.getAttribute("href").slice(1));
      if (section && section.getBoundingClientRect().top <= line) hit = a;
    });
    if (hit === current) return;
    if (current) current.removeAttribute("aria-current");
    current = hit;
    if (hit) {
      hit.setAttribute("aria-current", "true");
      if (nav.scrollWidth > nav.clientWidth) nav.scrollLeft = hit.offsetLeft - 16;
    }
  }
  window.addEventListener("scroll", mark, { passive: true });
  mark();
})();
