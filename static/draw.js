const canvas = document.querySelector("#canvas");
const context = canvas.getContext("2d");
const recognize = document.querySelector("#recognize");
const clear = document.querySelector("#clear");
const error = document.querySelector("#drawing-error");
const result = document.querySelector("#result");
const waiting = document.querySelector("#waiting");
const preview = document.querySelector("#preview").getContext("2d");

context.lineWidth = 22;
context.lineCap = "round";
context.strokeStyle = context.fillStyle = "#191d18";

let pointer = null;
let previous = null;
let busy = false;

function position(event) {
  const box = canvas.getBoundingClientRect();
  return [
    (event.clientX - box.left) * canvas.width / box.width,
    (event.clientY - box.top) * canvas.height / box.height,
  ];
}

canvas.addEventListener("pointerdown", (event) => {
  if (busy || pointer !== null || event.button !== 0) return;
  pointer = event.pointerId;
  canvas.setPointerCapture(pointer);
  previous = position(event);
  context.beginPath();
  context.arc(...previous, context.lineWidth / 2, 0, Math.PI * 2);
  context.fill();
  recognize.disabled = clear.disabled = false;
  error.hidden = true;
  result.hidden = true;
  waiting.hidden = false;
});

canvas.addEventListener("pointermove", (event) => {
  if (event.pointerId !== pointer) return;
  const next = position(event);
  context.beginPath();
  context.moveTo(...previous);
  context.lineTo(...next);
  context.stroke();
  previous = next;
});

function finishStroke(event) {
  if (event.pointerId === pointer) pointer = null;
}

for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
  canvas.addEventListener(name, finishStroke);
}

clear.addEventListener("click", () => {
  context.clearRect(0, 0, canvas.width, canvas.height);
  recognize.disabled = clear.disabled = true;
  error.hidden = result.hidden = true;
  waiting.hidden = false;
});

function samplePixels() {
  const sample = document.createElement("canvas");
  sample.width = sample.height = 56;
  const sampled = sample.getContext("2d");
  sampled.drawImage(canvas, 0, 0, sample.width, sample.height);
  const rgba = sampled.getImageData(0, 0, sample.width, sample.height).data;
  return Array.from({ length: 56 * 56 }, (_, index) => rgba[index * 4 + 3]);
}

recognize.addEventListener("click", async () => {
  busy = true;
  recognize.disabled = clear.disabled = true;
  recognize.textContent = "Распознаём…";
  error.hidden = true;
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pixels: samplePixels() }),
    });
    const data = await response.json();
    if (!response.ok) {
      error.textContent = data.error || "Не удалось распознать цифру.";
      error.hidden = false;
      return;
    }
    preview.clearRect(0, 0, 8, 8);
    data.pixels.forEach((value, index) => {
      preview.fillStyle = "rgba(255,255,255," + value / 16 + ")";
      preview.fillRect(index % 8, Math.floor(index / 8), 1, 1);
    });
    document.querySelector("#digit").textContent = data.digit;
    document.querySelector("#review-link").href = data.history_url;
    waiting.hidden = true;
    result.hidden = false;
  } catch {
    error.textContent = "Запрос не выполнен. Попробуйте ещё раз.";
    error.hidden = false;
  } finally {
    busy = false;
    recognize.disabled = clear.disabled = false;
    recognize.textContent = "Распознать";
  }
});
