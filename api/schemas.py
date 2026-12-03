"""Request and response models of the prediction API.

The input rules match src/data_validation.py (component B), so the API accepts exactly
the sessions that the training data could contain:
- page counts and category codes are whole numbers; codes start at 1
- durations and PageValues are non-negative
- BounceRates, ExitRates and SpecialDay are in [0, 1]
- Month and VisitorType use the UCI spellings (note "June", not "Jun")
- unknown fields are rejected, so a typo in a column name is an error, not a silent default
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Month = Literal[
    "Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
]
VisitorType = Literal["Returning_Visitor", "New_Visitor", "Other"]

FEATURE_COLUMNS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]


class Session(BaseModel):
    """One browsing session: the 17 raw input columns of the UCI dataset."""

    model_config = ConfigDict(
        extra="forbid",
        strict=False,
        json_schema_extra={
            "example": {
                "Administrative": 2,
                "Administrative_Duration": 64.0,
                "Informational": 0,
                "Informational_Duration": 0.0,
                "ProductRelated": 30,
                "ProductRelated_Duration": 1100.5,
                "BounceRates": 0.01,
                "ExitRates": 0.03,
                "PageValues": 12.4,
                "SpecialDay": 0.0,
                "Month": "Nov",
                "OperatingSystems": 2,
                "Browser": 2,
                "Region": 1,
                "TrafficType": 2,
                "VisitorType": "Returning_Visitor",
                "Weekend": False,
            }
        },
    )

    Administrative: int = Field(ge=0)
    Administrative_Duration: float = Field(ge=0)
    Informational: int = Field(ge=0)
    Informational_Duration: float = Field(ge=0)
    ProductRelated: int = Field(ge=0)
    ProductRelated_Duration: float = Field(ge=0)
    BounceRates: float = Field(ge=0, le=1)
    ExitRates: float = Field(ge=0, le=1)
    PageValues: float = Field(ge=0)
    SpecialDay: float = Field(ge=0, le=1)
    Month: Month
    OperatingSystems: int = Field(ge=1)
    Browser: int = Field(ge=1)
    Region: int = Field(ge=1)
    TrafficType: int = Field(ge=1)
    VisitorType: VisitorType
    Weekend: bool


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sessions: list[Session] = Field(min_length=1)
    # Optional override of the default decision threshold
    threshold: float | None = Field(default=None, ge=0, le=1)


class Prediction(BaseModel):
    probability: float
    will_purchase: bool


class PredictResponse(BaseModel):
    model_uri: str
    model_version: str | None
    threshold: float
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_uri: str
    model_version: str | None
    detail: str | None = None
