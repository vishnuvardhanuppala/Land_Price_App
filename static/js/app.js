(function () {
  "use strict";

  const stateSel = document.getElementById("field-State");
  const districtSel = document.getElementById("field-District");
  const citySel = document.getElementById("field-City");
  const localitySel = document.getElementById("field-Locality");
  const yearInput = document.getElementById("field-Year");
  const note = document.getElementById("autofill-note");

  let tree = {};

  function fillSelect(select, options, placeholder) {
    select.innerHTML = "";
    const ph = document.createElement("option");
    ph.value = "";
    ph.textContent = placeholder;
    ph.disabled = true;
    ph.selected = true;
    select.appendChild(ph);
    options.forEach((opt) => {
      const el = document.createElement("option");
      el.value = opt;
      el.textContent = opt;
      select.appendChild(el);
    });
  }

  function resetDownstream(from) {
    // from: "state" | "district" | "city"
    if (from === "state") {
      districtSel.innerHTML = "";
      districtSel.disabled = true;
      citySel.innerHTML = "";
      citySel.disabled = true;
      localitySel.innerHTML = "";
      localitySel.disabled = true;
    } else if (from === "district") {
      citySel.innerHTML = "";
      citySel.disabled = true;
      localitySel.innerHTML = "";
      localitySel.disabled = true;
    } else if (from === "city") {
      localitySel.innerHTML = "";
      localitySel.disabled = true;
    }
  }

  function onStateChange(auto) {
    const state = stateSel.value;
    resetDownstream("state");
    if (!state || !tree[state]) return;
    fillSelect(districtSel, Object.keys(tree[state]).sort(), "Select district");
    districtSel.disabled = false;
    if (auto && districtSel.dataset.initial && tree[state][districtSel.dataset.initial]) {
      districtSel.value = districtSel.dataset.initial;
      onDistrictChange(true);
    }
  }

  function onDistrictChange(auto) {
    const state = stateSel.value;
    const district = districtSel.value;
    resetDownstream("district");
    if (!state || !district || !tree[state] || !tree[state][district]) return;
    fillSelect(citySel, Object.keys(tree[state][district]).sort(), "Select city");
    citySel.disabled = false;
    if (auto && citySel.dataset.initial && tree[state][district][citySel.dataset.initial]) {
      citySel.value = citySel.dataset.initial;
      onCityChange(true);
    }
  }

  function onCityChange(auto) {
    const state = stateSel.value;
    const district = districtSel.value;
    const city = citySel.value;
    resetDownstream("city");
    if (!state || !district || !city) return;
    const localities = (tree[state] && tree[state][district] && tree[state][district][city]) || [];
    fillSelect(localitySel, localities.slice().sort(), "Select locality");
    localitySel.disabled = false;
    if (auto && localitySel.dataset.initial && localities.includes(localitySel.dataset.initial)) {
      localitySel.value = localitySel.dataset.initial;
      onLocalityChange();
    }
  }

  function currentLocation() {
    return {
      state: stateSel.value,
      district: districtSel.value,
      city: citySel.value,
      locality: localitySel.value,
    };
  }

  function locationComplete(loc) {
    return !!(loc.state && loc.district && loc.city && loc.locality);
  }

  function onLocalityChange() {
    const loc = currentLocation();
    if (!locationComplete(loc)) return;
    const qs = new URLSearchParams(loc).toString();
    fetch("/api/locality-meta?" + qs)
      .then((r) => r.json())
      .then((meta) => {
        for (const [field, value] of Object.entries(meta)) {
          const input = document.getElementById("field-" + field);
          if (input) input.value = value;
        }
        maybeAutofill();
      })
      .catch(() => {});
  }

  function maybeAutofill() {
    const loc = currentLocation();
    const year = yearInput.value;
    if (!locationComplete(loc) || !year) return;
    const qs = new URLSearchParams(Object.assign({ year: year }, loc)).toString();
    note.textContent = "Looking up location data\u2026";
    fetch("/api/autofill?" + qs)
      .then((r) => r.json())
      .then((data) => {
        note.textContent = data.note || "";
        const values = data.values || {};
        for (const [field, value] of Object.entries(values)) {
          const input = document.querySelector(
            '.autofill-input[name="' + CSS.escape(field) + '"]'
          );
          if (input && !input.dataset.userEdited) {
            input.value = value;
          }
        }
      })
      .catch(() => {
        note.textContent = "Couldn't reach the auto-fill service — you can still fill fields in manually.";
      });
  }

  // Mark a field as user-edited once touched, so a later re-fetch (e.g.
  // changing the year again) doesn't clobber a value someone already
  // reviewed and adjusted on purpose.
  document.addEventListener("input", (e) => {
    if (e.target.classList && e.target.classList.contains("autofill-input")) {
      e.target.dataset.userEdited = "1";
      e.target.classList.add("field-edited");
    }
  });

  stateSel.addEventListener("change", () => onStateChange(false));
  districtSel.addEventListener("change", () => onDistrictChange(false));
  citySel.addEventListener("change", () => onCityChange(false));
  localitySel.addEventListener("change", onLocalityChange);
  yearInput.addEventListener("change", maybeAutofill);

  fetch("/api/locations")
    .then((r) => r.json())
    .then((data) => {
      tree = data;
      fillSelect(stateSel, Object.keys(tree).sort(), "Select state");
      stateSel.disabled = false;
      if (stateSel.dataset.initial && tree[stateSel.dataset.initial]) {
        stateSel.value = stateSel.dataset.initial;
        onStateChange(true);
      }
    })
    .catch(() => {
      note.textContent = "Couldn't load the location list — check the server is running.";
    });
})();
