const tabs = document.querySelectorAll("nav button");
for (const tab of tabs) {
  tab.onclick = () => {
    const part = tab.getAttribute("aria-controls");
    document.body.dataset.part = part;
    for (const button of tabs) button.setAttribute("aria-pressed", button === tab);
    for (const form of document.forms) form.hidden = form.id !== part;
  };
}

const photo = document.querySelector("#photo");
const preview = document.querySelector("#preview");
const image = preview.querySelector("img");
photo.onchange = () => {
  const file = photo.files[0];
  preview.hidden = true;
  URL.revokeObjectURL(image.src);
  if (file && file.size <= 10 * 1024 * 1024) image.src = URL.createObjectURL(file);
};
image.onload = () => { preview.hidden = false; };

const message = document.querySelector("#message");
document.querySelector("#spam-example").onclick = () => showExample(message.defaultValue);
document.querySelector("#ham-example").onclick = () => showExample("Hey, are we still meeting today?");

function showExample(text) {
  message.value = text;
  message.form.querySelector("output").textContent = "";
}

for (const form of document.forms) {
  const output = form.querySelector("output");
  const button = form.querySelector("button[type=submit]");
  form.oninput = form.onreset = () => { output.textContent = ""; };

  form.onsubmit = async event => {
    event.preventDefault();
    button.disabled = true;
    output.classList.remove("error");
    output.textContent = "Predicting…";
    try {
      const response = await fetch(form.action, { method: "POST", body: new FormData(form) });
      const data = await response.json();
      // An edit clears the output. Don't show a prediction for the old input.
      if (output.textContent) {
        output.classList.toggle("error", !response.ok);
        output.textContent = response.ok ? data.result : data.detail;
      }
    } catch {
      if (output.textContent) {
        output.classList.add("error");
        output.textContent = "Check that the local server is running and try again.";
      }
    } finally {
      button.disabled = false;
    }
  };
}
