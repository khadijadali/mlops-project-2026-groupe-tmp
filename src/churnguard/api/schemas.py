"""Schémas Pydantic de l'API (validation stricte des entrées)."""

from typing import Literal

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    # Numériques optionnelles : le pipeline impute les valeurs manquantes
    Tenure: float | None = Field(None, ge=0, le=100)
    WarehouseToHome: float | None = Field(None, ge=0, le=200)
    HourSpendOnApp: float | None = Field(None, ge=0, le=24)
    OrderAmountHikeFromlastYear: float | None = Field(None, ge=0, le=100)
    CouponUsed: float | None = Field(None, ge=0, le=100)
    OrderCount: float | None = Field(None, ge=0, le=100)
    DaySinceLastOrder: float | None = Field(None, ge=0, le=400)
    # Numériques obligatoires
    NumberOfDeviceRegistered: int = Field(..., ge=1, le=20)
    SatisfactionScore: int = Field(..., ge=1, le=5)
    NumberOfAddress: int = Field(..., ge=1, le=50)
    CashbackAmount: float = Field(..., ge=0, le=1000)
    # Catégorielles
    PreferredLoginDevice: Literal["Computer", "Mobile Phone"]
    PreferredPaymentMode: Literal[
        "Cash on Delivery", "Credit Card", "Debit Card", "E wallet", "UPI"
    ]
    Gender: Literal["Female", "Male"]
    PreferedOrderCat: Literal[
        "Fashion", "Grocery", "Laptop & Accessory", "Mobile Phone", "Others"
    ]
    MaritalStatus: Literal["Divorced", "Married", "Single"]
    CityTier: Literal[1, 2, 3]
    Complain: Literal[0, 1]


class PredictionResponse(BaseModel):
    churn_probability: float
    churn: bool
    threshold: float


class BatchRequest(BaseModel):
    customers: list[CustomerFeatures] = Field(..., min_length=1, max_length=1000)


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
