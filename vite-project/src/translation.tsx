// src/components/Translation.tsx
import React, { useEffect, useRef, useState } from "react";
import "./translation.css";
import {
  FaCamera,
  FaBook,
  FaUser,
  FaGithub,
  FaVolumeUp,
  FaHandPaper,
  FaRedo
} from "react-icons/fa";

import { Hands, Results } from "@mediapipe/hands";
import { Camera } from "@mediapipe/camera_utils";
import {
  drawConnectors,
  HAND_CONNECTIONS,
} from "@mediapipe/drawing_utils";

const BACKEND_URL = "http://127.0.0.1:5000/predict";

const Translation: React.FC = () => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const handsRef = useRef<Hands | null>(null);
  const cameraRef = useRef<any>(null);
  const frameCountRef = useRef<number>(0);
  const sendingRef = useRef<boolean>(false);
  const [cameraOn, setCameraOn] = useState(false);
  const [prediction, setPrediction] = useState<string>("Waiting...");
  const [rawData, setRawData] = useState<any>(null);
  const lastSeenHandRef = useRef<number>(0);

  // NEW STATES for accumulated word
  const [fullWord, setFullWord] = useState<string>("");
  const lastAddedLetterRef = useRef<string | null>(null);
  const lastAddTimeRef = useRef<number>(0);

  useEffect(() => {
    const init = async () => {
      const hands = new Hands({
        locateFile: (file) =>
          `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`,
      });

      hands.setOptions({
        maxNumHands: 1,
        modelComplexity: 1,
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });

      hands.onResults(onResults);
      handsRef.current = hands;
    };

    init();

    return () => {
      handsRef.current?.close();
      handsRef.current = null;
    };
  }, []);

  useEffect(() => {
    const startCamera = async () => {
      if (!videoRef.current || !handsRef.current) return;

      if (videoRef.current.srcObject) {
        const tracks = (videoRef.current.srcObject as MediaStream).getTracks();
        tracks.forEach((t) => t.stop());
        videoRef.current.srcObject = null;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: 640, height: 480 },
          audio: false,
        });

        videoRef.current.srcObject = stream;
        await videoRef.current.play();

        cameraRef.current = new Camera(videoRef.current, {
          onFrame: async () => {
            if (handsRef.current) {
              await handsRef.current.send({ image: videoRef.current! });
            }
          },
          width: 640,
          height: 480,
        });

        cameraRef.current.start();
      } catch (err) {
        console.error("Camera start error:", err);
        alert("Camera access denied or unavailable.");
        setCameraOn(false);
      }
    };

    const stopCamera = () => {
      if (videoRef.current?.srcObject) {
        const tracks = (videoRef.current.srcObject as MediaStream).getTracks();
        tracks.forEach((t) => t.stop());
        videoRef.current.srcObject = null;
      }
      if (cameraRef.current?.stop) {
        try {
          cameraRef.current.stop();
        } catch {}
      }
    };

    if (cameraOn) startCamera();
    else stopCamera();

    return () => {
      stopCamera();
    };
  }, [cameraOn]);

  const onResults = async (results: Results) => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(results.image, 0, 0, canvas.width, canvas.height);

    if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
      lastSeenHandRef.current = Date.now();
      for (const landmarks of results.multiHandLandmarks) {
        // Draw smooth green connectors
        drawConnectors(ctx, landmarks, HAND_CONNECTIONS, {
          color: "#00FF88",
          lineWidth: 4,
        });

        // Custom landmark styling for cleaner look
        landmarks.forEach((landmark) => {
          const x = landmark.x * canvas.width;
          const y = landmark.y * canvas.height;
          ctx.beginPath();
          ctx.arc(x, y, 6, 0, 2 * Math.PI); // bigger radius for visibility
          ctx.fillStyle = "rgba(255, 0, 0, 0.8)"; // semi-transparent red
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.strokeStyle = "#FFFFFF"; // white border for contrast
          ctx.stroke();
        });
      }
    }

    frameCountRef.current = (frameCountRef.current ?? 0) + 1;
    if (frameCountRef.current % 30 === 0 && !sendingRef.current) {
      sendingRef.current = true;
      try {
        const tempCanvas = document.createElement("canvas");
        tempCanvas.width = video.videoWidth || 640;
        tempCanvas.height = video.videoHeight || 480;
        const tctx = tempCanvas.getContext("2d");
        tctx?.drawImage(video, 0, 0, tempCanvas.width, tempCanvas.height);

        tempCanvas.toBlob(
          async (blob) => {
            if (!blob) {
              sendingRef.current = false;
              return;
            }
            const formData = new FormData();
            formData.append("image", blob, "frame.jpg");

            try {
              const res = await fetch(BACKEND_URL, {
                method: "POST",
                body: formData,
              });
              if (!res.ok) {
                const txt = await res.text();
                console.error("Server error:", res.status, txt);
                setPrediction("Server error");
              } else {
                const data = await res.json();
                setRawData(data);
                console.log("Prediction received:", data);

                if (data.class) {
                  setPrediction(
                    `${data.class} (${(data.confidence * 100).toFixed(1)}%)`
                  );

                  // NEW: Add letter to accumulated word if confident enough
                  if (data.confidence >= 0.8) {
                    const letter = data.class;
                    const now = Date.now();
                    if (
                      letter !== lastAddedLetterRef.current ||
                      now - lastAddTimeRef.current > 1500
                    ) {
                      setFullWord((prev) => prev + letter);
                      lastAddedLetterRef.current = letter;
                      lastAddTimeRef.current = now;
                    }
                  }
                } else if (data.error) {
                  setPrediction(`Error: ${data.error}`);
                } else {
                  setPrediction("No prediction");
                }
              }
            } catch (err) {
              console.error("Prediction error:", err);
              setPrediction("Could not connect to server");
            } finally {
              sendingRef.current = false;
            }
          },
          "image/jpeg",
          0.8
        );
      } catch (err) {
        console.error("Frame send error:", err);
        sendingRef.current = false;
      }
    }

    const timeSinceHand = Date.now() - (lastSeenHandRef.current || 0);
    if (timeSinceHand > 1500) {
      setPrediction((prev) =>
        prev.includes("Error") ? prev : `${prev} — No hand detected`
      );
    }
  };

  const toggleCamera = () => setCameraOn((s) => !s);
  const resetWord = () => {
    setFullWord("");
    lastAddedLetterRef.current = null;
    lastAddTimeRef.current = 0;
  };

  return (
    <div className="translation-container">
      <header className="header">
        <FaHandPaper className="header-icon" />
        <h1>Sign Language Translator</h1>
        <p className="subtitle">Translate hand gestures to text using AI</p>
      </header>

      <main className="main">
        <section className="card camera-section">
          <h2>
            <FaCamera className="icon" /> Live Camera Feed
          </h2>
          <div className="camera-wrapper" style={{ position: "relative" }}>
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className="camera-video"
              style={{ width: "100%", borderRadius: 12 }}
            />
            <canvas
              ref={canvasRef}
              className="overlay-canvas"
              style={{
                position: "absolute",
                left: 0,
                top: 0,
                pointerEvents: "none",
                width: "100%",
                height: "100%",
                borderRadius: 12,
              }}
            />
          </div>
        </section>

        <section className="card prediction-section">
          <h2>
            <FaBook className="icon" /> Prediction
          </h2>
          <div
            className="prediction-box"
            style={{
              background:
                rawData?.confidence >= 0.8
                  ? "#d4f8d4"
                  : rawData?.confidence >= 0.5
                  ? "#fff5cc"
                  : "#f8d4d4",
            }}
          >
            {prediction}
          </div>

          {/* NEW: Show accumulated word */}
          <div className="word-box">
            <strong>Current Word:</strong> {fullWord || "(empty)"}
          </div>

          {rawData && (
            <div className="debug-box">
              <strong>Debug Info:</strong>
              <pre>{JSON.stringify(rawData, null, 2)}</pre>
            </div>
          )}
        </section>
      </main>

      <section className="controls">
        <h3>Controls</h3>
        <div className="buttons">
          <button onClick={toggleCamera} className="start-btn">
            <FaCamera className="btn-icon" />{" "}
            {cameraOn ? "Stop Camera" : "Start Camera"}
          </button>
          <button className="speak-btn">
            <FaVolumeUp className="btn-icon" /> Speak
          </button>
          <button onClick={resetWord} className="reset-btn">
            <FaRedo className="btn-icon" /> Reset Word
          </button>
        </div>
      </section>

      <footer className="footer">
        <div>
          <h4>
            <FaUser /> Credits
          </h4>
          <p>Built with React + MediaPipe</p>
        </div>
        <div>
          <h4>
            <FaBook /> Resources
          </h4>
          <a href="#">ASL Guide & Dataset</a>
        </div>
        <div>
          <h4>
            <FaGithub /> Links
          </h4>
          <a href="#">GitHub Repository</a>
          <br />
          <a href="#">Contact Developer</a>
        </div>
      </footer>

      <div className="footer-bottom">
        © 2024 Sign Language Translator. All rights reserved.
      </div>
    </div>
  );
};

export default Translation;