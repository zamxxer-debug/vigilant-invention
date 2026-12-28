import * as ort from "onnxruntime-web/wasm";
import "./style.css";

const CLASS_NAMES = [
  "Chameleon",
  "Crocodile_Alligator",
  "Frog",
  "Gecko",
  "Iguana",
  "Lizard",
  "Salamander",
  "Snake",
  "Toad",
  "Turtle_Tortoise",
];

const DISPLAY_NAMES = {
  Crocodile_Alligator: "Crocodile / Alligator",
  Turtle_Tortoise: "Turtle / Tortoise",
};
const NORMALIZE_MEAN = [0.485, 0.456, 0.406];
const NORMALIZE_STD = [0.229, 0.224, 0.225];
const FALLBACK_INPUT_SIZE = 224;
const APP_BASE_URL = import.meta.env.BASE_URL;

const elements = {
  modelDot: document.querySelector("#model-dot"),
  modelStatus: document.querySelector("#model-status"),
  camera: document.querySelector("#camera"),
  photo: document.querySelector("#photo-preview"),
  emptyState: document.querySelector("#empty-state"),
  liveTag: document.querySelector("#live-tag"),
  cameraState: document.querySelector("#camera-state"),
  cameraMessage: document.querySelector("#camera-message"),
  startButton: document.querySelector("#start-camera"),
  stopButton: document.querySelector("#stop-camera"),
  upload: document.querySelector("#image-upload"),
  resultEmpty: document.querySelector("#result-empty"),
  resultContent: document.querySelector("#result-content"),
  matchLabel: document.querySelector("#match-label"),
  topClass: document.querySelector("#top-class"),
  confidence: document.querySelector("#confidence"),
  scoreFill: document.querySelector("#score-fill"),
  alternates: document.querySelector("#alternates"),
  installButton: document.querySelector("#install-app"),
  installDialog: document.querySelector("#install-dialog"),
  installInstructions: document.querySelector("#install-instructions"),
  closeInstallDialog: document.querySelector("#close-install-dialog"),
};

const inferenceCanvas = document.createElement("canvas");
const inferenceContext = inferenceCanvas.getContext("2d", { willReadFrequently: true });
let session;
let modelLoadError;
let inputSize = [FALLBACK_INPUT_SIZE, FALLBACK_INPUT_SIZE];
let cameraStream;
let cameraLoopActive = false;
let photoUrl;

function setModelStatus(message, state) {
  elements.modelStatus.textContent = message;
  elements.modelDot.className = `status-dot ${state}`;
}

function setCameraMessage(message, isError = false) {
  elements.cameraMessage.textContent = message;
  elements.cameraMessage.classList.toggle("is-error", isError);
}

function displayName(className) {
  return DISPLAY_NAMES[className] ?? className;
}

async function loadModel() {
  const modelBase = `${APP_BASE_URL}models/`;
  session = await ort.InferenceSession.create(`${modelBase}mobilenet_reptiles.onnx`, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
    externalData: [
      {
        path: "mobilenet_reptiles.onnx.data",
        data: `${modelBase}mobilenet_reptiles.onnx.data`,
      },
    ],
  });

  const input = session.inputMetadata[0];
  if (!input) {
    throw new Error("The ONNX model does not declare an input.");
  }
  const dimensions = input.shape;
  if (dimensions.length >= 4) {
    const height = Number(dimensions.at(-2));
    const width = Number(dimensions.at(-1));
    if (Number.isFinite(height) && height > 0) inputSize[0] = height;
    if (Number.isFinite(width) && width > 0) inputSize[1] = width;
  }

  elements.startButton.disabled = false;
  setModelStatus("MODEL READY", "is-ready");
  setCameraMessage("Allow camera access when your browser asks.");
}

function preprocessFrame(source, sourceWidth, sourceHeight) {
  const [height, width] = inputSize;
  inferenceCanvas.width = width;
  inferenceCanvas.height = height;

  const cropSize = Math.min(sourceWidth, sourceHeight);
  const cropX = (sourceWidth - cropSize) / 2;
  const cropY = (sourceHeight - cropSize) / 2;
  inferenceContext.drawImage(
    source,
    cropX,
    cropY,
    cropSize,
    cropSize,
    0,
    0,
    width,
    height,
  );

  const pixels = inferenceContext.getImageData(0, 0, width, height).data;
  const planeSize = width * height;
  const tensorData = new Float32Array(3 * planeSize);
  for (let pixel = 0; pixel < planeSize; pixel += 1) {
    for (let channel = 0; channel < 3; channel += 1) {
      const value = pixels[pixel * 4 + channel] / 255;
      tensorData[channel * planeSize + pixel] =
        (value - NORMALIZE_MEAN[channel]) / NORMALIZE_STD[channel];
    }
  }

  return new ort.Tensor("float32", tensorData, [1, 3, height, width]);
}

function softmax(values) {
  const max = Math.max(...values);
  const exponentials = values.map((value) => Math.exp(value - max));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return exponentials.map((value) => value / total);
}

function showPrediction(probabilities, label = "BEST MATCH") {
  const ranked = probabilities
    .map((score, index) => ({ className: CLASS_NAMES[index], score }))
    .sort((left, right) => right.score - left.score)
    .slice(0, 3);

  const [best, ...alternates] = ranked;
  elements.resultEmpty.hidden = true;
  elements.resultContent.hidden = false;
  elements.matchLabel.textContent = label;
  elements.topClass.textContent = displayName(best.className);
  elements.confidence.textContent = `${Math.round(best.score * 100)}% model score`;
  elements.scoreFill.style.width = `${Math.round(best.score * 100)}%`;
  elements.alternates.replaceChildren(
    ...alternates.map((item, index) => {
      const row = document.createElement("li");
      const name = document.createElement("span");
      const score = document.createElement("span");
      name.textContent = displayName(item.className);
      score.textContent = `${Math.round(item.score * 100)}%`;
      row.append(name, score);
      row.setAttribute("aria-label", `Alternative ${index + 1}`);
      return row;
    }),
  );
}

async function classify(source, width, height, label) {
  if (!session) {
    const detail = modelLoadError?.message;
    throw new Error(
      detail
        ? `The classification model failed to load: ${detail}`
        : "The classification model is not ready. Wait for it to load, then try again.",
    );
  }
  const tensor = preprocessFrame(source, width, height);
  const outputs = await session.run({ [session.inputNames[0]]: tensor });
  const output = outputs[session.outputNames[0]];
  if (!output || output.data.length !== CLASS_NAMES.length) {
    throw new Error(`Expected ${CLASS_NAMES.length} class scores from the model.`);
  }
  showPrediction(softmax(Array.from(output.data)), label);
}

async function runCameraLoop() {
  while (cameraLoopActive && cameraStream) {
    if (elements.camera.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
      try {
        await classify(
          elements.camera,
          elements.camera.videoWidth,
          elements.camera.videoHeight,
          "LIVE READ",
        );
      } catch (error) {
        cameraLoopActive = false;
        setCameraMessage(`Classification stopped: ${error.message}`, true);
        stopCamera();
        return;
      }
    }
    await new Promise((resolve) => window.setTimeout(resolve, 350));
  }
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    setCameraMessage("Camera access is unavailable. Open this site on HTTPS or localhost.", true);
    return;
  }

  elements.startButton.disabled = true;
  setCameraMessage("Waiting for camera permission…");
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: "environment" } },
    });
    elements.camera.srcObject = cameraStream;
    await elements.camera.play();
    elements.camera.hidden = false;
    elements.photo.hidden = true;
    elements.emptyState.hidden = true;
    elements.liveTag.hidden = false;
    elements.cameraState.textContent = "CAMERA LIVE";
    elements.stopButton.disabled = false;
    setCameraMessage("Live classification is running on this device.");
    cameraLoopActive = true;
    void runCameraLoop();
  } catch (error) {
    cameraStream?.getTracks().forEach((track) => track.stop());
    cameraStream = undefined;
    elements.startButton.disabled = false;
    const message =
      error.name === "NotAllowedError"
        ? "Camera permission was denied. Allow access in your browser settings and try again."
        : error.name === "NotFoundError"
          ? "No camera was found. Choose an image to classify instead."
          : `Could not start the camera: ${error.message}`;
    setCameraMessage(message, true);
  }
}

function stopCamera() {
  cameraLoopActive = false;
  cameraStream?.getTracks().forEach((track) => track.stop());
  cameraStream = undefined;
  elements.camera.srcObject = null;
  elements.camera.hidden = true;
  elements.liveTag.hidden = true;
  elements.cameraState.textContent = "CAMERA OFF";
  elements.stopButton.disabled = true;
  elements.startButton.disabled = !session;
  if (!elements.photo.src || elements.photo.hidden) {
    elements.emptyState.hidden = false;
  }
}

elements.startButton.addEventListener("click", () => void startCamera());
elements.stopButton.addEventListener("click", () => {
  stopCamera();
  setCameraMessage("Camera stopped. Start it again or choose a photo.");
});

elements.upload.addEventListener("change", async (event) => {
  const [file] = event.target.files;
  if (!file) return;

  stopCamera();
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photoUrl = URL.createObjectURL(file);
  elements.photo.src = photoUrl;
  elements.photo.hidden = false;
  elements.emptyState.hidden = true;
  elements.cameraState.textContent = "PHOTO SELECTED";
  setCameraMessage("Classifying selected image…");
  try {
    await elements.photo.decode();
    await classify(elements.photo, elements.photo.naturalWidth, elements.photo.naturalHeight, "PHOTO READ");
    setCameraMessage("Image classified locally on this device.");
  } catch (error) {
    setCameraMessage(`Could not classify this image: ${error.message}`, true);
  }
  event.target.value = "";
});

window.addEventListener("beforeunload", () => {
  cameraStream?.getTracks().forEach((track) => track.stop());
  if (photoUrl) URL.revokeObjectURL(photoUrl);
});

function configureInstallPrompt() {
  const isStandalone =
    window.matchMedia("(display-mode: standalone)").matches || navigator.standalone === true;
  if (isStandalone) return;

  const isIOS =
    /iPhone|iPad|iPod/i.test(navigator.userAgent) ||
    (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  elements.installButton.hidden = !isIOS;

  let installPrompt;
  window.addEventListener("beforeinstallprompt", (event) => {
    event.preventDefault();
    installPrompt = event;
    elements.installButton.hidden = false;
  });

  elements.installButton.addEventListener("click", async () => {
    if (installPrompt) {
      await installPrompt.prompt();
      const { outcome } = await installPrompt.userChoice;
      installPrompt = undefined;
      if (outcome === "accepted") elements.installButton.hidden = true;
      return;
    }

    elements.installInstructions.textContent = isIOS
      ? "In Safari, tap Share, then choose Add to Home Screen."
      : "Open your browser menu and choose Install app or Add to Home screen.";
    elements.installDialog.showModal();
  });

  elements.closeInstallDialog.addEventListener("click", () => {
    elements.installDialog.close();
  });
  window.addEventListener("appinstalled", () => {
    elements.installButton.hidden = true;
  });
}

async function prepareOfflineApp() {
  if (!import.meta.env.PROD) return;
  if (!("serviceWorker" in navigator)) {
    throw new Error("This browser does not support offline app installation.");
  }

  setModelStatus("PREPARING OFFLINE", "is-loading");
  setCameraMessage("Downloading the app and classifier for offline use…");
  const registration = await navigator.serviceWorker.register(`${APP_BASE_URL}sw.js`);
  const installingWorker = registration.installing;

  if (installingWorker) {
    await new Promise((resolve, reject) => {
      const onStateChange = () => {
        if (installingWorker.state === "activated") {
          installingWorker.removeEventListener("statechange", onStateChange);
          resolve();
        } else if (installingWorker.state === "redundant") {
          installingWorker.removeEventListener("statechange", onStateChange);
          reject(new Error("The offline files could not be prepared."));
        }
      };
      installingWorker.addEventListener("statechange", onStateChange);
      onStateChange();
    });
  } else {
    await navigator.serviceWorker.ready;
  }
}

function showModelLoadError(error) {
  modelLoadError = error;
  console.error("Could not load the reptile classifier:", error);
  setModelStatus("MODEL UNAVAILABLE", "is-error");
  const message = error.message.includes("mobilenet_reptiles.onnx.data")
    ? "This ONNX model needs its companion weights file: mobilenet_reptiles.onnx.data. Add it to public/models/ and reload."
    : `Could not load the model: ${error.message}`;
  setCameraMessage(message, true);
}

async function initializeApplication() {
  configureInstallPrompt();
  let offlineSetupError;
  try {
    await prepareOfflineApp();
  } catch (error) {
    offlineSetupError = error;
    console.error("Could not prepare the offline app:", error);
  }

  try {
    await loadModel();
    if (offlineSetupError) {
      setCameraMessage(`App is ready online, but offline setup failed: ${offlineSetupError.message}`, true);
    }
  } catch (error) {
    showModelLoadError(error);
  }
}

void initializeApplication();
