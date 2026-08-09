import asyncio
import json

import uvicorn
from Controller import Controller
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import traceback

from TrainingManager import TrainingManager, TrainingAlreadyRunning, _STREAM_END

from api.model_routes import router as model_router
from api.camera_routes import router as camera_router
from api.people_routes import router as people_router

app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(model_router)
app.include_router(camera_router)
app.include_router(people_router)


@app.get("/")
def read_root():
    return {"Hello": "World"}




# ------------------------- model --------------------------------------------




# to start: activate the venv
# then run: uvicorn main:app
