from pydantic import BaseModel

class ModerationRequest(BaseModel):
    title:         str | None = None
    body:          str
    communityName: str
    contentType:   str              # "Post" | "Reply"
    contentId:     int | None = None
    authorUserId:  int | None = None
    traceId:       str | None = None