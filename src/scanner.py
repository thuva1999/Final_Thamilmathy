"""Leaf scanner for the app: a scanner-like camera (Streamlit custom component).

Why not st.camera_input: it is small, often starts with the selfie camera and has no guide.
This one opens the back camera, shows a frame for the leaf and crops the photo to that
frame, so the model gets a square close-up like its training photos.

  scan_leaf(texts, key="scanner_0")   # after a capture: st.session_state["scan_photo"]

The frame is only a guide: the scanner does not check that there is a leaf in it.
The photo goes straight to the app (session memory); nothing is written to disk here.
"""
import base64
import binascii

import streamlit as st

HTML = """
<div class="scan">
  <video playsinline muted autoplay></video>
  <div class="frame"><i></i><i></i><i></i><i></i><span class="line"></span></div>
  <div class="hint"></div>
  <button class="flash" type="button" hidden>⚡</button>
  <button class="shot" type="button" disabled></button>
  <div class="blocked" hidden>
    <p></p>
    <label><span></span><input type="file" accept="image/*" capture="environment"></label>
  </div>
</div>
"""

CSS = """
.scan { position: relative; width: 100%; max-width: 460px; margin: 0 auto; aspect-ratio: 3 / 4;
  background: #101510; border-radius: 20px; overflow: hidden; font-family: inherit; }
video { width: 100%; height: 100%; object-fit: cover; display: block; }
.frame { position: absolute; left: 9%; width: 82%; aspect-ratio: 1; top: 45%;
  transform: translateY(-50%); border-radius: 18px;
  box-shadow: 0 0 0 999px rgba(0, 0, 0, .45); overflow: hidden; pointer-events: none; }
.frame i { position: absolute; width: 38px; height: 38px; border: 5px solid #8be28b; }
.frame i:nth-child(1) { top: 0; left: 0; border-right: 0; border-bottom: 0; border-top-left-radius: 18px; }
.frame i:nth-child(2) { top: 0; right: 0; border-left: 0; border-bottom: 0; border-top-right-radius: 18px; }
.frame i:nth-child(3) { bottom: 0; left: 0; border-right: 0; border-top: 0; border-bottom-left-radius: 18px; }
.frame i:nth-child(4) { bottom: 0; right: 0; border-left: 0; border-top: 0; border-bottom-right-radius: 18px; }
.line { position: absolute; left: 4%; right: 4%; height: 3px; border-radius: 3px; background: #8be28b;
  box-shadow: 0 0 12px 3px rgba(139, 226, 139, .6); animation: scan 2.6s ease-in-out infinite alternate; }
@keyframes scan { from { top: 5%; } to { top: 94%; } }
@media (prefers-reduced-motion: reduce) { .line { animation: none; top: 50%; } }
.hint { position: absolute; top: 10px; left: 12px; right: 12px; text-align: center; color: #fff;
  font-size: .95rem; font-weight: 700; text-shadow: 0 1px 4px #000; }
.shot { position: absolute; bottom: 14px; left: 50%; transform: translateX(-50%); width: 74px;
  height: 74px; border-radius: 50%; background: #fff; border: 6px solid #2e7d32; cursor: pointer;
  box-shadow: 0 0 0 4px rgba(255, 255, 255, .85); }
.shot:active { background: #cfe8cf; }
.shot:disabled { opacity: .4; }
.flash { position: absolute; bottom: 28px; right: 22px; width: 48px; height: 48px; font-size: 1.3rem;
  border-radius: 50%; border: 0; background: rgba(255, 255, 255, .3); cursor: pointer; }
.flash.on { background: #ffe082; }
.blocked { position: absolute; inset: 0; background: #f6faf3; color: #1f2a1f; padding: 24px;
  display: flex; flex-direction: column; justify-content: center; align-items: center;
  text-align: center; gap: 14px; }
.blocked label { background: #2e7d32; color: #fff; font-weight: 700; border-radius: 14px;
  padding: 14px 22px; cursor: pointer; }
.blocked input { position: absolute; width: 1px; height: 1px; opacity: 0; }
[hidden] { display: none !important; }
"""

JS = """
const MAX_SIDE = 1024;   // px; the model only needs 224, the rest is for a clear preview

export default function (component) {
  const { parentElement, data, setTriggerValue } = component;
  const $ = (selector) => parentElement.querySelector(selector);
  const video = $("video"), shot = $(".shot"), flash = $(".flash"), blocked = $(".blocked");
  let stream = null, closed = false;

  $(".hint").textContent = data.hint;
  shot.setAttribute("aria-label", data.shot);
  flash.setAttribute("aria-label", data.flash);
  $(".blocked p").textContent = data.blocked;
  $(".blocked label span").textContent = data.phone_camera;

  const stop = () => { if (stream) stream.getTracks().forEach((track) => track.stop()); stream = null; };

  // Draw part of a video/image on a canvas and send it to Python as a JPEG
  const send = (source, x, y, width, height) => {
    const scale = Math.min(1, MAX_SIDE / Math.max(width, height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    canvas.getContext("2d").drawImage(source, x, y, width, height, 0, 0, canvas.width, canvas.height);
    shot.disabled = true;
    setTriggerValue("photo", canvas.toDataURL("image/jpeg", 0.92));
    stop();
  };

  shot.onclick = () => {
    if (!video.videoWidth) return;
    // The video fills its box like "object-fit: cover": convert the frame to video pixels
    const box = video.getBoundingClientRect(), frame = $(".frame").getBoundingClientRect();
    const zoom = Math.max(box.width / video.videoWidth, box.height / video.videoHeight);
    const side = Math.min(frame.width / zoom, video.videoWidth, video.videoHeight);
    const centerX = video.videoWidth / 2 + (frame.left + frame.width / 2 - box.left - box.width / 2) / zoom;
    const centerY = video.videoHeight / 2 + (frame.top + frame.height / 2 - box.top - box.height / 2) / zoom;
    const x = Math.min(Math.max(centerX - side / 2, 0), video.videoWidth - side);
    const y = Math.min(Math.max(centerY - side / 2, 0), video.videoHeight - side);
    video.pause();
    send(video, x, y, side, side);
  };

  flash.onclick = async () => {
    const on = !flash.classList.contains("on");
    try {
      await stream.getVideoTracks()[0].applyConstraints({ advanced: [{ torch: on }] });
      flash.classList.toggle("on", on);
    } catch (error) { flash.hidden = true; }
  };

  // Camera blocked: use the phone's own camera app instead
  $(".blocked input").onchange = (event) => {
    const file = event.target.files[0];
    if (!file) return;
    const image = new Image(), url = URL.createObjectURL(file);
    image.onload = () => { send(image, 0, 0, image.naturalWidth, image.naturalHeight); URL.revokeObjectURL(url); };
    image.src = url;
  };

  const start = async () => {
    blocked.hidden = true;
    try {
      const media = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } },
      });
      if (closed) { media.getTracks().forEach((track) => track.stop()); return; }
      stream = media;
      video.onloadedmetadata = () => { shot.disabled = false; };
      video.srcObject = media;
      video.play().catch(() => {});
      const track = media.getVideoTracks()[0];
      const abilities = track.getCapabilities ? track.getCapabilities() : {};
      flash.hidden = !abilities.torch;
    } catch (error) {
      if (!closed) blocked.hidden = false;
    }
  };
  start();

  return () => { closed = true; stop(); };   // leaving the page or tab turns the camera off
}
"""

_component = st.components.v2.component("cottoncare_scanner", html=HTML, css=CSS, js=JS)


def decode_photo(data_url):
    """'data:image/jpeg;base64,...' from the browser -> bytes (None if it is not a JPEG)."""
    prefix = "data:image/jpeg;base64,"
    if not isinstance(data_url, str) or not data_url.startswith(prefix):
        return None
    try:
        return base64.b64decode(data_url[len(prefix):], validate=True) or None
    except binascii.Error:
        return None


def scan_leaf(texts, key):
    """Show the scanner. texts: hint, shot, flash, blocked, phone_camera.
    The photo (JPEG bytes) is stored in st.session_state["scan_photo"] before the page is
    drawn again, so the result replaces the camera at once."""
    def store_photo():
        photo = decode_photo(st.session_state[key].photo)
        if photo:
            st.session_state["scan_photo"] = photo

    _component(data=texts, key=key, on_photo_change=store_photo)
