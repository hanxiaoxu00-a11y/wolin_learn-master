# =============================================================================
# 红楼梦 — 后端服务（FastAPI）
# =============================================================================
# 启动（在 99_test_h 目录下）：
#   python my_honglou_server.py
# 然后浏览器打开 http://127.0.0.1:8300
#
# 启动时会自动判断建表：没有表建表插数 / 有表没数据插数 / 有表有数据只查询
# =============================================================================

import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from my_honglou_milvus import ensure_data, load_collection, ask
from my_honglou_frontend import get_html


@asynccontextmanager
async def lifespan(app):
    ensure_data()
    load_collection()
    yield


app = FastAPI(title="红楼梦对话", lifespan=lifespan)


class ChatReq(BaseModel):
    message: str
    role: str = ""
    history: list = []


@app.get("/", response_class=HTMLResponse)
def index():
    return get_html()


@app.post("/api/chat")
def chat(req: ChatReq):
    try:
        messages = ask(req.message, role=req.role, history=req.history)
        return JSONResponse({"messages": messages})
    except Exception as e:
        return JSONResponse({"error": str(e)})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8300)
