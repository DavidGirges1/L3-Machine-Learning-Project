import { classifyPixels, resizeRgb } from "./classifier.mjs";

const fileInput = document.querySelector("#file");
const chooseButton = document.querySelector("#choose");
const classifyButton = document.querySelector("#classify");
const dropZone = document.querySelector("#drop-zone");
const uploadContent = document.querySelector("#upload-content");
const photo = document.querySelector("#photo");
const filename = document.querySelector("#filename");
const error = document.querySelector("#error");
const result = document.querySelector("#result");
const resultIcon = document.querySelector("#result-icon");
const resultLabel = document.querySelector("#result-label");
const resultDetail = document.querySelector("#result-detail");
const materials = document.querySelectorAll("#materials li");
const supportedTypes = new Set(["image/jpeg", "image/png"]);
const maxBytes = 10 * 1024 * 1024;
const maxPixels = 24_000_000;

let currentImage;
let currentUrl;
let selectedPhoto = 0;
let modelRequest;

function clearPhoto() {
  if (currentUrl) URL.revokeObjectURL(currentUrl);
  currentImage?.close();
  currentImage = undefined;
  currentUrl = undefined;
  photo.removeAttribute("src");
  photo.hidden = true;
  uploadContent.hidden = false;
  filename.hidden = true;
  dropZone.classList.remove("has-photo");
  chooseButton.textContent = "Choose photo";
  classifyButton.disabled = true;
}

function showError(message) {
  error.textContent = message;
  error.hidden = !message;
}

function showResult(label, detail, prediction = false) {
  resultLabel.textContent = label;
  resultDetail.textContent = detail;
  resultIcon.hidden = !prediction && label === "Classifying…";
  result.classList.toggle("has-prediction", prediction);
  for (const material of materials) {
    material.classList.toggle("selected", prediction && material.dataset.label === label);
  }
}

async function usePhoto(file) {
  const request = ++selectedPhoto;
  clearPhoto();
  showError("");
  showResult("Ready when you are", "Choose a photo, then select Classify image.");
  if (!file) return;

  if ((!supportedTypes.has(file.type) && (file.type || !/\.(jpe?g|png)$/i.test(file.name))) || file.size > maxBytes) {
    showError("Choose a JPG or PNG image no larger than 10 MB.");
    return;
  }

  let image;
  try {
    image = await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch {
    if (request === selectedPhoto) showError("This image could not be opened. Try another JPG or PNG.");
    return;
  }
  if (request !== selectedPhoto) {
    image.close();
    return;
  }
  if (image.width * image.height > maxPixels) {
    image.close();
    showError("Choose a photo with fewer than 24 megapixels.");
    return;
  }

  currentImage = image;
  currentUrl = URL.createObjectURL(file);
  photo.src = currentUrl;
  photo.hidden = false;
  uploadContent.hidden = true;
  filename.textContent = file.name;
  filename.hidden = false;
  dropZone.classList.add("has-photo");
  chooseButton.textContent = "Change photo";
  classifyButton.disabled = false;
  showResult("Photo ready", "Select Classify image to get a prediction.");
}

function loadModel() {
  modelRequest ??= fetch(new URL("./model.json", import.meta.url))
    .then(response => {
      if (!response.ok) throw new Error("Model download failed.");
      return response.json();
    })
    .catch(error => {
      modelRequest = undefined;
      throw error;
    });
  return modelRequest;
}

chooseButton.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  if (file) void usePhoto(file);
  fileInput.value = "";
});
dropZone.addEventListener("dragover", event => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = "copy";
  dropZone.classList.add("dragging");
});
dropZone.addEventListener("dragleave", event => {
  if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove("dragging");
});
dropZone.addEventListener("drop", event => {
  event.preventDefault();
  dropZone.classList.remove("dragging");
  if (event.dataTransfer.files[0]) void usePhoto(event.dataTransfer.files[0]);
});

classifyButton.addEventListener("click", async () => {
  if (!currentImage) return;
  const request = selectedPhoto;
  classifyButton.disabled = true;
  showError("");
  showResult("Classifying…", "Reading the image.");
  try {
    const model = await loadModel();
    if (request !== selectedPhoto) return;
    const canvas = document.createElement("canvas");
    canvas.width = currentImage.width;
    canvas.height = currentImage.height;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    context.fillStyle = "#fff";
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(currentImage, 0, 0);
    const { data } = context.getImageData(0, 0, canvas.width, canvas.height);
    const pixels = resizeRgb(data, canvas.width, canvas.height);
    showResult(classifyPixels(pixels, model), "Predicted material", true);
  } catch {
    if (request !== selectedPhoto) return;
    showResult("Photo ready", "You can try classifying again.");
    showError("The prediction couldn’t run. Try again or choose a different photo.");
  } finally {
    if (request === selectedPhoto) classifyButton.disabled = false;
  }
});
