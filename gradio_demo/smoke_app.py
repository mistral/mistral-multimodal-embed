"""Functional test of the gradio demo via gradio_client (run inside the container)."""

from pathlib import Path

from gradio_client import Client, handle_file

client = Client("http://localhost:7860", verbose=False)
print("connected to gradio app")


# --- retrieval ---
def item_info(item: dict | tuple) -> tuple[str, str]:
    """Gallery items come back as dicts (path/caption) — normalize."""
    if isinstance(item, dict):
        path = item.get("path") or item.get("url") or ""
        cap = item.get("caption") or item.get("name") or ""
        return str(cap), str(path).split("/")[-1]
    return str(item[1]), str(item[0]).split("/")[-1]


for q in ["a person cooking in a kitchen", "a dog running on a beach"]:
    images, videos = client.predict(query=q, api_name="/retrieve")
    img_cap, img_name = item_info(images[0])
    vid_cap, vid_name = item_info(videos[0])
    print(f"retrieve({q!r}):")
    print(f"  top image: {img_cap}  {img_name}")
    print(f"  top video: {vid_cap}  {vid_name}")

# --- classification ---
assets = Path(__file__).resolve().parent.parent / "assets"
for img in ["demo_image_0.jpg", "demo_image_1.jpg", "demo_image_2.jpg"]:
    label = client.predict(
        image=handle_file(str(assets / "images" / img)), api_name="/classify"
    )
    # gradio Label serializes as {"label": top, "confidences": [{label, confidence}, ...]}
    confidences = (
        label["confidences"]
        if isinstance(label, dict) and "confidences" in label
        else [{"label": k, "confidence": v} for k, v in label.items()]
    )
    top = max(confidences, key=lambda d: d["confidence"])
    print(f"classify({img}): top = {top['label']!r} ({top['confidence']:.2%})")
print("GRADIO FUNCTIONAL TEST OK")
