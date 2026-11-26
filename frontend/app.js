// // // frontend/app.js
// // const video = document.getElementById('video');
// // const canvas = document.getElementById('canvas');
// // const captureBtn = document.getElementById('capture');
// // const resultDiv = document.getElementById('result');

// // async function startCamera() {
// //   const stream = await navigator.mediaDevices.getUserMedia({ video: true });
// //   video.srcObject = stream;
// // }

// // function captureFrameToBase64() {
// //   // We'll scale the video feed down to 28x28 so backend receives correct size
// //   const ctx = canvas.getContext('2d');
// //   // draw the center square of the video into the 28x28 canvas
// //   const vw = video.videoWidth, vh = video.videoHeight;
// //   const size = Math.min(vw, vh);
// //   const sx = (vw - size) / 2;
// //   const sy = (vh - size) / 2;
// //   ctx.drawImage(video, sx, sy, size, size, 0, 0, 28, 28);
// //   // optional: convert to grayscale by manipulating pixels (backend preprocess also handles it)
// //   return canvas.toDataURL('image/png');
// // }

// // captureBtn.onclick = async () => {
// //   const b64 = captureFrameToBase64();
// //   resultDiv.innerText = "Predicting...";
// //   try {
// //     const resp = await fetch('http://localhost:8000/predict', {
// //       method: 'POST',
// //       headers: { 'Content-Type': 'application/json' },
// //       body: JSON.stringify({ image_base64: b64 })
// //     });
// //     const j = await resp.json();
// //     resultDiv.innerText = `Predicted: ${j.predicted} (conf ${j.confidence.toFixed(2)})`;
// //   } catch (err) {
// //     resultDiv.innerText = "Error: " + err.message;
// //     console.error(err);
// //   }
// // }

// // startCamera();



















// // frontend/app.js
// const video = document.getElementById('video');
// const canvas = document.getElementById('canvas');
// const captureBtn = document.getElementById('capture');
// const resultDiv = document.getElementById('result');
// const contBtn = document.getElementById('predict-cont');

// let continuous = false;
// let contInterval = null;
// const API_URL = 'http://localhost:8000/predict'; // change if server is elsewhere

// async function startCamera() {
//   try {
//     const stream = await navigator.mediaDevices.getUserMedia({ video: true });
//     video.srcObject = stream;
//     await video.play();
//   } catch (err) {
//     alert('Unable to access camera: ' + err.message);
//   }
// }

// function captureFrameToBase64() {
//   const ctx = canvas.getContext('2d');
//   const vw = video.videoWidth, vh = video.videoHeight;
//   if (vw === 0 || vh === 0) {
//     return null;
//   }
//   // take center square area and draw into 28x28 canvas
//   const size = Math.min(vw, vh);
//   const sx = (vw - size) / 2;
//   const sy = (vh - size) / 2;
//   ctx.drawImage(video, sx, sy, size, size, 0, 0, 28, 28);
//   return canvas.toDataURL('image/png');
// }

// async function predictOnce() {
//   const b64 = captureFrameToBase64();
//   if (!b64) {
//     resultDiv.innerText = "Result: camera not ready";
//     return;
//   }
//   resultDiv.innerText = "Result: predicting...";
//   try {
//     const resp = await fetch(API_URL, {
//       method: 'POST',
//       headers: { 'Content-Type': 'application/json' },
//       body: JSON.stringify({ image_base64: b64 })
//     });
//     if (!resp.ok) {
//       throw new Error(`Server error ${resp.status}`);
//     }
//     const j = await resp.json();
//     resultDiv.innerText = `Result: ${j.predicted} (conf ${j.confidence.toFixed(2)})`;
//   } catch (err) {
//     resultDiv.innerText = "Error: " + err.message;
//   }
// }

// captureBtn.onclick = predictOnce;

// contBtn.onclick = () => {
//   continuous = !continuous;
//   contBtn.innerText = continuous ? "Stop Continuous" : "Continuous Predict (Toggle)";
//   if (continuous) {
//     contInterval = setInterval(predictOnce, 1200);
//   } else {
//     clearInterval(contInterval);
//   }
// }

// startCamera();















const video = document.getElementById("video");
const capture = document.getElementById("capture");
const result = document.getElementById("result");

navigator.mediaDevices.getUserMedia({video:true})
.then(stream=>video.srcObject=stream);

capture.addEventListener("click", async ()=>{
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video,0,0);
    const dataURL = canvas.toDataURL("image/png");

    const res = await fetch("http://localhost:8000/predict",{
        method:"POST",
        headers:{"Content-Type":"application/json"},
        body: JSON.stringify({image_base64:dataURL})
    });
    const data = await res.json();
    result.innerText = `Predicted: ${data.predicted} (${(data.confidence*100).toFixed(1)}%)`;
});
