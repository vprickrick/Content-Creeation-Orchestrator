(function () {
  "use strict";

  document.addEventListener("click", function (event) {
    var button = event.target.closest("[data-copy]");
    if (!button || !navigator.clipboard) return;

    var value = button.getAttribute("data-copy");
    navigator.clipboard.writeText(value).then(function () {
      var original = button.textContent;
      button.textContent = "Copied";
      window.setTimeout(function () {
        button.textContent = original;
      }, 1400);
    });
  });

  function updateDirectedFields() {
    var chosen = document.querySelector('input[name="ideation_mode"]:checked');
    var fields = document.querySelector("[data-directed-fields]");
    if (!chosen || !fields) return;
    fields.hidden = chosen.value !== "DIRECTED";
  }

  document.addEventListener("change", function (event) {
    if (event.target.matches('input[name="ideation_mode"]')) updateDirectedFields();
  });
  updateDirectedFields();

  document.addEventListener("click", function (event) {
    function renumber(group) {
      var label = group.querySelector(".field-heading label").textContent.trim();
      group.querySelectorAll(".repeatable__row").forEach(function (row, index) {
        row.querySelector("input").setAttribute("aria-label", label + " item " + (index + 1));
        row.querySelector("[data-remove-item]").setAttribute("aria-label", "Remove " + label.toLowerCase() + " item " + (index + 1));
      });
    }
    var add = event.target.closest("[data-add-item]");
    if (add) {
      var group = add.closest("[data-repeatable]");
      var items = group.querySelector("[data-repeatable-items]");
      var first = items.querySelector(".repeatable__row");
      var row = first.cloneNode(true);
      row.querySelector("input").value = "";
      items.appendChild(row);
      renumber(group);
      row.querySelector("input").focus();
      return;
    }
    var remove = event.target.closest("[data-remove-item]");
    if (remove) {
      var repeatableGroup = remove.closest("[data-repeatable]");
      var rows = remove.closest("[data-repeatable-items]");
      var rowToRemove = remove.closest(".repeatable__row");
      if (rows.children.length === 1) rowToRemove.querySelector("input").value = "";
      else rowToRemove.remove();
      renumber(repeatableGroup);
    }
  });

  document.addEventListener("submit", function (event) {
    var form = event.target.closest("[data-mutation-form]");
    if (!form || form.dataset.accepted === "true") return;
    form.dataset.accepted = "true";
    window.setTimeout(function () {
      form.querySelectorAll("button[type=submit]").forEach(function (button) {
        button.disabled = true;
        button.setAttribute("aria-disabled", "true");
      });
    }, 0);
  });

  var operation = document.querySelector("[data-operation-url]");
  if (operation) {
    var statusNode = operation.querySelector("[data-operation-state]");
    var messageNode = operation.querySelector("[data-operation-message]");
    var retryForm = operation.querySelector("[data-retry-form]");
    var debugNode = operation.querySelector("[data-operation-debug]");
    function poll() {
      fetch(operation.dataset.operationUrl, { credentials: "same-origin", headers: { "Accept": "application/json" } })
        .then(function (response) { if (!response.ok) throw new Error("Status unavailable"); return response.json(); })
        .then(function (data) {
          statusNode.textContent = data.state.charAt(0) + data.state.slice(1).toLowerCase();
          if (data.state === "SUCCEEDED" && data.redirect_url) { operation.setAttribute("aria-busy", "false"); window.location.assign(data.redirect_url); return; }
          if (data.state === "FAILED") {
            operation.setAttribute("aria-busy", "false");
            messageNode.textContent = data.error_message || "The operation could not be completed.";
            messageNode.hidden = false;
            retryForm.hidden = false;
            if (data.debug_detail) { debugNode.querySelector("pre").textContent = data.debug_detail; debugNode.hidden = false; }
            return;
          }
          window.setTimeout(poll, 1500);
        })
        .catch(function () { window.setTimeout(poll, 3000); });
    }
    if (statusNode.textContent.trim().toUpperCase() !== "FAILED") poll();
  }
})();
