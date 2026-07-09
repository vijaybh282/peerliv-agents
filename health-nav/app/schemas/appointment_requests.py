from pydantic import BaseModel, ConfigDict, Field


class ClassifyPrepItemRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    appointment_id: int = Field(alias="appointmentId")
    trace_id: str = Field(alias="traceId")
    prep_item_id: int = Field(alias="prepItemId")
    raw_text: str = Field(alias="rawText")


class SuggestQuestionsRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    appointment_id: int = Field(alias="appointmentId")
    trace_id: str = Field(alias="traceId")


class PlainLanguageRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    appointment_id: int = Field(alias="appointmentId")
    trace_id: str = Field(alias="traceId")
    doctor_raw_notes: str = Field(alias="doctorRawNotes")
