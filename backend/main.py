
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import FastAPI, File, HTTPException, UploadFile

from fastapi.middleware.cors import CORSMiddleware

from starlette.concurrency import run_in_threadpool

from backend.services.image_analysis_service import ImageAnalysisService


MAX_UPLOAD_SIZE = 15 * 1024 * 1024  # 15 MB

ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
}


@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Starting FakeSight API...")

    # Load both models once when the server starts.
    app.state.analyzer = ImageAnalysisService()

    print("FakeSight API is ready!")

    yield

    print("Shutting down FakeSight API...")


app = FastAPI(
    title="FakeSight API",
    description="AI-generated image and face manipulation detection API",
    version="1.0.0",
    lifespan=lifespan
)

# Allow the React development server to communicate with FastAPI.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

@app.get("/")
async def root():
    return {
        "message": "Welcome to FakeSight API",
        "status": "running"
    }


@app.get("/health")
async def health():
    analyzer = getattr(app.state, "analyzer", None)

    return {
        "status": "healthy" if analyzer is not None else "initializing",
        "models_loaded": analyzer is not None
    }


@app.post("/api/analyze")
async def analyze_image(file: UploadFile = File(...)):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename provided."
        )

    extension = Path(file.filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format. Use JPG, JPEG, PNG or WEBP."
        )

    temporary_path = None

    try:
        image_data = await file.read(MAX_UPLOAD_SIZE + 1)

        if not image_data:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        if len(image_data) > MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Image exceeds the 15 MB upload limit."
            )

        # Save the uploaded image temporarily.
        with NamedTemporaryFile(
            suffix=extension,
            delete=False
        ) as temporary_file:

            temporary_file.write(image_data)
            temporary_path = Path(temporary_file.name)

        # Run both detection pipelines.
        result = await run_in_threadpool(
            app.state.analyzer.analyze,
            temporary_path
        )

        result["image"] = Path(
            file.filename.replace("\\", "/")
        ).name

        return result

    except HTTPException:
        raise

    except (ValueError, OSError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except Exception as error:
        print(f"Analysis error: {error}")

        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during image analysis."
        ) from error

    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()

        await file.close()
