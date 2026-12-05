
import { useEffect, useRef, useState } from "react";
import "./App.css";

const API_URL = "http://127.0.0.1:8000";

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const fileInputRef = useRef(null);

  useEffect(() => {
    if (!selectedFile) {
      setPreview(null);
      return;
    }

    const imageUrl = URL.createObjectURL(selectedFile);
    setPreview(imageUrl);

    return () => URL.revokeObjectURL(imageUrl);
  }, [selectedFile]);

  const handleFile = (file) => {
    if (!file) return;

    const allowedTypes = [
      "image/jpeg",
      "image/png",
      "image/webp"
    ];

    if (!allowedTypes.includes(file.type)) {
      setError("Please select a JPG, PNG or WEBP image.");
      return;
    }

    if (file.size > 15 * 1024 * 1024) {
      setError("Image size must not exceed 15 MB.");
      return;
    }

    setSelectedFile(file);
    setResult(null);
    setError("");
  };

  const handleDrop = (event) => {
    event.preventDefault();

    const file = event.dataTransfer.files[0];
    handleFile(file);
  };

  const analyzeImage = async () => {
    if (!selectedFile) {
      setError("Please select an image first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const response = await fetch(`${API_URL}/api/analyze`, {
        method: "POST",
        body: formData
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Image analysis failed.");
      }

      setResult(data);

    } catch (err) {
      setError(
        err.message ||
        "Unable to connect to FakeSight API. Check whether FastAPI is running."
      );
    } finally {
      setLoading(false);
    }
  };

  const resetAnalysis = () => {
    setSelectedFile(null);
    setResult(null);
    setError("");

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const getStatusColor = (prediction) => {
    if (prediction === "REAL") return "real";
    if (prediction === "FAKE" || prediction === "AI_GENERATED") {
      return "fake";
    }
    return "neutral";
  };

  const ai = result?.ai_image_detection;
  const face = result?.face_manipulation_detection;

  return (
    <div className="app">
      <header className="navbar">
        <a className="brand" href="/">
          <span className="brand-icon">F</span>
          FakeSight
        </a>

        <span className="nav-label">IMAGE AUTHENTICITY ANALYSIS</span>

        <div className="api-indicator">
          <span className="status-dot"></span>
          Local Analysis
        </div>
      </header>

      <main className="main-content">
        <section className="hero">
          <div className="eyebrow">
            <span></span>
            AI-POWERED IMAGE DETECTION
          </div>

          <h1>
            Can you trust
            <br />
            <span>what you see?</span>
          </h1>

          <p className="hero-description">
            Analyze images for AI-generated content and manipulated faces
            using independent deep learning detection models.
          </p>
        </section>

        <section className="workspace">
          <div className="section-heading">
            <div>
              <h2>Analyze an image</h2>
              <p>Upload an image to begin your authenticity check.</p>
            </div>

            {selectedFile && (
              <button className="text-button" onClick={resetAnalysis}>
                Clear image
              </button>
            )}
          </div>

          <div
            className={`upload-area ${preview ? "has-preview" : ""}`}
            onDragOver={(event) => event.preventDefault()}
            onDrop={handleDrop}
            onClick={() => {
              if (!preview) fileInputRef.current?.click();
            }}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".jpg,.jpeg,.png,.webp"
              hidden
              onChange={(event) =>
                handleFile(event.target.files[0])
              }
            />

            {preview ? (
              <div className="preview-container">
                <img
                  src={preview}
                  alt="Selected image preview"
                  className="image-preview"
                />

                <div className="preview-info">
                  <div>
                    <strong>{selectedFile.name}</strong>
                    <span>
                      {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB
                    </span>
                  </div>

                  <button
                    className="change-button"
                    onClick={(event) => {
                      event.stopPropagation();
                      fileInputRef.current?.click();
                    }}
                  >
                    Change image
                  </button>
                </div>
              </div>
            ) : (
              <div className="upload-placeholder">
                <div className="upload-icon">↑</div>
                <h3>Drop your image here</h3>
                <p>or click to browse files</p>
                <span className="file-formats">
                  JPG · JPEG · PNG · WEBP
                </span>
                <span className="file-limit">Maximum file size: 15 MB</span>
              </div>
            )}
          </div>

          {error && (
            <div className="error-message">
              <span>!</span> {error}
            </div>
          )}

          <button
            className="analyze-button"
            onClick={analyzeImage}
            disabled={!selectedFile || loading}
          >
            {loading ? (
              <>
                <span className="spinner"></span>
                Analyzing image...
              </>
            ) : (
              <>
                Analyze Image <span>→</span>
              </>
            )}
          </button>

          {loading && (
            <p className="loading-note">
              Running ConvNeXtV2 and face manipulation analysis.
              This may take a little while on CPU.
            </p>
          )}
        </section>

        {result && (
          <section className="results-section">
            <div className="results-heading">
              <div>
                <div className="eyebrow">
                  <span></span>
                  ANALYSIS COMPLETE
                </div>
                <h2>Detection results</h2>
                <p>Image: {result.image}</p>
              </div>

              <button className="text-button" onClick={resetAnalysis}>
                Analyze another image
              </button>
            </div>

            <div className="result-grid">
              <article className="result-card">
                <div className="result-card-heading">
                  <span className="result-icon">AI</span>
                  <span>WHOLE-IMAGE ANALYSIS</span>
                </div>

                <h3>AI-generated image detection</h3>

                {ai?.status === "completed" ? (
                  <>
                    <div className="prediction-row">
                      <span>Prediction</span>
                      <strong className={getStatusColor(ai.prediction)}>
                        {ai.prediction.replace("_", " ")}
                      </strong>
                    </div>

                    <div className="score-block">
                      <div>
                        <span>Real score</span>
                        <strong>{ai.real_score}%</strong>
                      </div>
                      <div className="progress-track">
                        <div
                          className="progress-fill real-fill"
                          style={{ width: `${ai.real_score}%` }}
                        ></div>
                      </div>
                    </div>

                    <div className="score-block">
                      <div>
                        <span>AI-generated score</span>
                        <strong>{ai.ai_generated_score}%</strong>
                      </div>
                      <div className="progress-track">
                        <div
                          className="progress-fill fake-fill"
                          style={{ width: `${ai.ai_generated_score}%` }}
                        ></div>
                      </div>
                    </div>
                  </>
                ) : (
                  <p className="not-available">
                    Whole-image analysis was not completed.
                  </p>
                )}
              </article>

              <article className="result-card">
                <div className="result-card-heading">
                  <span className="result-icon">FD</span>
                  <span>FACE-LEVEL ANALYSIS</span>
                </div>

                <h3>Face manipulation detection</h3>

                {face?.status === "no_face_detected" ? (
                  <div className="no-face">
                    <span className="no-face-icon">○</span>
                    <strong>No face detected</strong>
                    <p>
                      Face manipulation analysis is not applicable
                      to this image.
                    </p>
                  </div>
                ) : face?.status === "completed" ? (
                  <>
                    <div className="prediction-row">
                      <span>Faces detected</span>
                      <strong>{face.faces_detected}</strong>
                    </div>

                    {face.results.map((item) => (
                      <div className="face-result" key={item.face_id}>
                        <div className="face-title">
                          <strong>Face {item.face_id}</strong>
                          <span
                            className={getStatusColor(item.prediction)}
                          >
                            {item.prediction}
                          </span>
                        </div>

                        <div className="score-block">
                          <div>
                            <span>Real score</span>
                            <strong>{item.real_score}%</strong>
                          </div>
                          <div className="progress-track">
                            <div
                              className="progress-fill real-fill"
                              style={{ width: `${item.real_score}%` }}
                            ></div>
                          </div>
                        </div>

                        <div className="score-block">
                          <div>
                            <span>Fake score</span>
                            <strong>{item.fake_score}%</strong>
                          </div>
                          <div className="progress-track">
                            <div
                              className="progress-fill fake-fill"
                              style={{ width: `${item.fake_score}%` }}
                            ></div>
                          </div>
                        </div>

                        <p className="confidence">
                          Detection confidence:{" "}
                          {(item.detection_confidence * 100).toFixed(2)}%
                        </p>
                      </div>
                    ))}
                  </>
                ) : (
                  <p className="not-available">
                    Face analysis was not completed.
                  </p>
                )}
              </article>
            </div>

            <p className="disclaimer">
              Model scores are outputs, not calibrated probabilities or
              proof of authenticity. Results may be incorrect.
              The two detection pipelines operate independently.
            </p>
          </section>
        )}
      </main>

      <footer>
        <span>FakeSight © 2026</span>
        <span>AI Image & Face Manipulation Detection</span>
        <span>Local inference · CPU powered</span>
      </footer>
    </div>
  );
}

export default App;
