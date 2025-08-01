from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, computed_field
from typing import Annotated, Literal
import pandas as pd
import xgboost as xgb

model = xgb.XGBRegressor()
model.load_model("Electricity_cost.json")

# with open("Electricity_cost.pkl", "rb") as f:
#     Xg = pickle.load(f)

app = FastAPI()

class inputs(BaseModel):

    siteArea: Annotated[int, Field(gt=0,description="Represents the physical size of the property in (square meters)", example=1360)]
    waterConsumption: Annotated[float, Field(gt=0, description="Total water consumption in (liters/day)", example=1000.0)]
    recyclingRate: Annotated[int, Field(gt=0, le=100, description="In Percentage", example=50)]
    utilisationRate: Annotated[int, Field(gt=0, le=100, description="In Percentage", example=75)]
    airQualityIndex: Annotated[int, Field(gt=0, description="Air quality index value", example=50)]
    issueResolutionTime: Annotated[int, Field(gt=0, description="A proxy for operational efficiency in (Hours)", example=60)]
    residentCount: Annotated[int, Field(gt=0, description="Number of residents in the property", example=4)]
    structureType: Annotated[Literal["Mixed-use", "Residential", "Commercial","Industrial"],Field(description="Type of structure", example="Residential")]

    @computed_field
    @property
    def structureTypeNumeric(self) -> int:
        structure_mapping = {
            "Commercial": 0,
            "Industrial": 1,
            "Mixed-use": 2,
            "Residential": 3
        }
        return structure_mapping.get(self.structureType, -1)
    


@app.get("/")
def hello():
    return {"message": "Predict monthly electricity cost for a property using environmental, operational, and structural features"}

@app.post("/predict")
def predict_cost(data: inputs):
    try:
        input_data = pd.DataFrame([{
            'site area': data.siteArea,
            'water consumption': data.waterConsumption,
            'recycling rate': data.recyclingRate,
            'utilisation rate': data.utilisationRate,
            'air qality index': data.airQualityIndex,
            'issue reolution time': data.issueResolutionTime,
            'resident count': data.residentCount,
            'Label_stType': data.structureTypeNumeric
        }])
        prediction = model.predict(input_data)[0]
        return JSONResponse(status_code=200,content={"prediction in US Dollars": round(float(prediction),2)})
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

