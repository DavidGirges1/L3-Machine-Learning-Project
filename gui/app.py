"""Serve the three project interfaces from one local application."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from gui.backend.main import app as zomato_api
from part_c_text.api.server import app as sms_api

GUI_DIR = Path(__file__).resolve().parent
app = FastAPI(title="Machine Learning Project")
app.mount("/zomato-api", zomato_api)
app.mount("/sms-api", sms_api)


@app.get("/")
def home():
    return FileResponse(GUI_DIR / "index.html")


def missing_build(command):
    def response():
        return PlainTextResponse(f"Build this tab first with: {command}", status_code=503)

    return response


for route, directory, build_command in (
    ("/zomato", GUI_DIR / "frontend" / "dist", "npm --prefix gui/frontend run build"),
    ("/trashnet", GUI_DIR / "trashnet", ""),
    ("/sms", GUI_DIR.parent / "part_c_text" / "web" / "dist", "npm --prefix part_c_text/web run build"),
):
    if (directory / "index.html").is_file():
        app.mount(route, StaticFiles(directory=directory, html=True), name=route[1:])
        continue

    app.add_api_route(f"{route}/", missing_build(build_command))
