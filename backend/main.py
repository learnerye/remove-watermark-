import logging
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles

from inpaint_engine import auto_remove_watermark, get_available_engines, inpaint_image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI 去水印")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok", "engines": get_available_engines()}


@app.get("/api/engines")
async def engines():
    return {"engines": get_available_engines()}


@app.post("/api/auto-remove")
async def auto_remove(image: UploadFile = File(...)):
    image_bytes = await image.read()
    logger.info("Received auto-remove request: image=%s bytes", len(image_bytes))

    if not image_bytes:
        raise HTTPException(status_code=400, detail="图片为空，请重新上传。")

    try:
        result_bytes = auto_remove_watermark(image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Auto-remove failed")
        raise HTTPException(status_code=500, detail=f"处理失败：{exc}") from exc

    logger.info("Auto-remove finished: result=%s bytes", len(result_bytes))
    return Response(content=result_bytes, media_type="image/png")


@app.post("/api/inpaint")
async def inpaint(
    image: UploadFile = File(...),
    mask: UploadFile = File(...),
    engine: str = Form("opencv"),
    mask_expand: int = Form(8),
    mask_feather: int = Form(12),
):
    image_bytes = await image.read()
    mask_bytes = await mask.read()

    logger.info(
        "Received inpaint request: image=%s bytes, mask=%s bytes, engine=%s",
        len(image_bytes),
        len(mask_bytes),
        engine,
    )

    if not image_bytes or not mask_bytes:
        raise HTTPException(status_code=400, detail="图片或涂抹区域为空，请重新上传。")

    try:
        result_bytes = inpaint_image(
            image_bytes=image_bytes,
            mask_bytes=mask_bytes,
            engine=engine,
            mask_expand=max(0, min(mask_expand, 64)),
            mask_feather=max(0, min(mask_feather, 64)),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"LaMa 模型文件未找到，已无法使用高质量模式：{exc}",
        ) from exc
    except ModuleNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"当前环境缺少高质量模式依赖：{exc.name}",
        ) from exc
    except Exception as exc:
        logger.exception("Inpaint failed")
        raise HTTPException(status_code=500, detail=f"处理失败：{exc}") from exc

    logger.info("Inpaint finished: result=%s bytes", len(result_bytes))
    return Response(content=result_bytes, media_type="image/png")


frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
if frontend_dir.is_dir():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
