# Reptile Lens

A browser-based reptile image classifier powered by your `mobilenet_reptiles.onnx` model. Camera frames are processed locally in your browser; images are not uploaded to a server.

## Run locally

```bash
npm install
npm run dev
```

Open the displayed localhost URL, wait for the model to load, then select **Start camera** and allow camera access. Camera access requires HTTPS in production (localhost is allowed for development).

You can also classify a photo with **Choose an image**. The app reports the most likely class and its model score among Chameleon, Crocodile/Alligator, Frog, Gecko, Iguana, Lizard, Salamander, Snake, Toad, and Turtle/Tortoise.

## Build and deploy

```bash
npm run build
npm run preview
```

Deploy the generated `dist/` directory to any static host, such as Netlify, Vercel, or GitHub Pages. The model and ONNX Runtime WebAssembly files are included in the build. Configure the host to serve the site over HTTPS to enable camera access.

## Install on a phone

Deploy the site over HTTPS, open it in Safari on iPhone/iPad or Chrome on Android, and choose **Install app** or **Add to Home Screen**. Open the installed app once while online so it can cache the app, model, and runtime; after that, classification works offline. The initial download includes the model weights and is about 32 MB. Camera access still requires the installed app to have camera permission.

## Model notes

The model is loaded from `public/models/mobilenet_reptiles.onnx` and runs in-browser with ONNX Runtime Web. Its matching external tensor file, `public/models/mobilenet_reptiles.onnx.data`, is loaded with the model. Keep the files together if replacing or deploying the model. The app resizes a center-cropped camera frame to the model's input dimensions and applies the standard ImageNet RGB normalization. If your model was trained with different preprocessing, update `preprocessFrame` in `src/main.js` to match it.

This is image classification, not object detection: it assigns a class to the whole frame and does not locate animals with bounding boxes. Predictions are limited to the ten classes above.
