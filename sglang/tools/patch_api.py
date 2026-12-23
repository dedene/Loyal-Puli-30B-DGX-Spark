"""Add the NAL attribution to normal and streaming responses before the server starts."""
import os
from pathlib import Path
import sys

path = Path(sys.argv[1])
source = path.read_text()
anchor = "app.router.route_class = ORJSONRoute"
middleware = '''
@app.middleware("http")
async def puli_credit(request, call_next):
    from fastapi.responses import JSONResponse

    # SGLang can accept arbitrary model names. Reject traffic for the daily model.
    if request.method == "POST" and request.url.path.startswith("/v1/"):
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "Expected JSON"}, status_code=400)
        if not isinstance(body, dict) or body.get("model") != "loyal-puli":
            return JSONResponse({"error": "Unknown model"}, status_code=404)
    response = await call_next(request)
    response.headers["X-Model-Credit"] = "Based on Loyal Puli 30B by Loyal (https://loyal.ai), unpacked to BF16"
    return response

'''
if os.environ.get("PULI_DECODE") == "packed":
    middleware = middleware.replace("unpacked to BF16", "packed decode with BF16 prefill")
if source.count(anchor) != 1:
    sys.exit("Unexpected SGLang app definition")
if middleware not in source:
    path.write_text(source.replace(anchor, anchor + "\n" + middleware))
