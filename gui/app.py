from datetime import datetime
from functools import cache
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from part_a_numerical import predict_zomato
from part_b_images import predict_trashnet
from part_c_text import predict_sms

app = FastAPI(title="Machine Learning Project")
folder = Path(__file__).parent
app.mount("/static", StaticFiles(directory=folder / "static"))


@app.get("/")
def home():
    return FileResponse(folder / "index.html")


@cache
def load_model(part):
    # Load each model on first use so the other tabs still work if one is missing.
    loaders = {
        "A": predict_zomato.load_regressor,
        "B": predict_trashnet.load_classifier,
        "C": predict_sms.load_classifier,
    }
    try:
        return loaders[part]()
    except (OSError, EOFError, KeyError, ValueError) as error:
        message = f"Model unavailable. Follow the Part {part} setup in the README."
        raise HTTPException(503, message) from error


@app.post("/delivery")
async def delivery(request: Request):
    order = dict(await request.form())
    try:
        whole_numbers = ("Delivery_person_Age", "Vehicle_condition", "multiple_deliveries")
        for field, (low, high) in predict_zomato.NUMERIC_RANGES.items():
            number = float(order[field])
            if not low <= number <= high:
                raise ValueError
            if field in whole_numbers and not number.is_integer():
                raise ValueError

        # HTML uses YYYY-MM-DD, but the training data uses DD-MM-YYYY.
        date = datetime.strptime(order["Order_Date"], "%Y-%m-%d")
        order["Order_Date"] = date.strftime("%d-%m-%Y")
        datetime.strptime(order["Time_Orderd"], "%H:%M")
    except (KeyError, ValueError, TypeError) as error:
        raise HTTPException(400, "Check the order values, date and time.") from error

    model = load_model("A")
    encoder = model["encoder"]
    for name, options in zip(encoder.feature_names_in_, encoder.categories_):
        if name in predict_zomato.CATEGORIES and order.get(name) not in options:
            raise HTTPException(400, "Choose a valid option for each order field.")

    minutes = predict_zomato.predict_minutes(model, order)
    return {"result": f"Estimated time: {minutes:.2f} minutes"}


@app.post("/waste")
def waste(photo: UploadFile):
    if photo.size > 10 * 1024 * 1024:
        raise HTTPException(400, "Choose a JPG or PNG no larger than 10 MB.")
    try:
        with Image.open(photo.file, formats=("JPEG", "PNG")) as image:
            if image.width * image.height > 24_000_000:
                raise HTTPException(400, "Choose a photo of 24 megapixels or less.")
            image.load()
            label = predict_trashnet.predict_image(load_model("B"), image)
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise HTTPException(400, "Could not read the image. Try another JPG or PNG.") from error
    return {"result": f"Material: {label.capitalize()}"}


@app.post("/sms")
def sms(message: str = Form("")):
    try:
        label = predict_sms.predict_sms(load_model("C"), message)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    return {"result": "Spam" if label == "spam" else "Ham (not spam)"}
