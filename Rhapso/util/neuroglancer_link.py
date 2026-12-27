
"""Create a Neuroglancer state for one Zarr store using its own metadata."""
import json
import math
from pathlib import Path
from urllib.parse import quote, urlsplit


class NeuroglancerLinkGenerator:
    def __init__(self, zarr_path, vmin=0, vmax=65535,
                 viewer_url="https://neuroglancer-demo.appspot.com/",
                 source_url=None, output_json=None):
        self.zarr_path = str(zarr_path).rstrip("/")
        self.vmin, self.vmax = float(vmin), float(vmax)
        self.viewer_url = viewer_url.split("#", 1)[0].rstrip("/") + "/"
        self.source_url = source_url
        self.output_json = output_json or self.zarr_path + "/neuroglancer.json"
        if not all(math.isfinite(v) for v in (self.vmin, self.vmax)) or self.vmin >= self.vmax:
            raise ValueError("Neuroglancer intensity range needs finite vmin < vmax.")

    def _source(self):
        import fsspec
        attempts = (False, True) if self.zarr_path.startswith("s3://") else (None,)
        failure = None
        for anon in attempts:
            try:
                options = {"skip_instance_cache": True}
                if anon is not None:
                    options["anon"] = anon
                fs, base = fsspec.core.url_to_fs(self.zarr_path, **options)
                def read(name):
                    try:
                        with fs.open(base.rstrip("/") + "/" + name, "r") as handle:
                            return json.load(handle)
                    except FileNotFoundError:
                        return None
                meta = read("zarr.json")
                attrs = (meta or {}).get("attributes", {}) if meta is not None else (read(".zattrs") or {})
                ome = attrs.get("ome", attrs)
                if ome.get("multiscales"):
                    return "", True
                if (meta or {}).get("node_type") == "array" or read(".zarray") is not None:
                    return "", False
                child = read("0/zarr.json")
                if (child or {}).get("node_type") == "array" or read("0/.zarray") is not None:
                    return "/0", False
                raise ValueError("No OME-Zarr multiscale metadata or Zarr array found at this store or its 0 array.")
            except Exception as error:
                failure = error
        raise RuntimeError(f"Cannot read Zarr metadata at {self.zarr_path}") from failure

    def run(self):
        import fsspec
        suffix, calibrated = self._source()
        source = self.source_url or self.zarr_path
        if not urlsplit(source).scheme or urlsplit(source).scheme == "file":
            raise ValueError("Local Zarr data needs a browser-accessible HTTP(S) source_url; a file:// URL cannot serve it to Neuroglancer.")
        if urlsplit(source).scheme not in {"s3", "gs", "http", "https"}:
            raise ValueError("Use an S3, GCS, or HTTP(S) Zarr source URL.")
        source = source.rstrip("/") + suffix + "/|zarr:"
        name = self.zarr_path.rsplit("/", 1)[-1] or "Fused image"
        state = {
            "layers": [{
                "type": "image", "name": name, "source": source,
                "shader": "#uicontrol invlerp normalized\nvoid main() { emitGrayscale(normalized()); }",
                "shaderControls": {"normalized": {"range": [self.vmin, self.vmax]}},
                "visible": True,
            }],
            "layout": "4panel", "showAxisLines": False, "showScaleBar": True,
        }
        # Let the native reader use the Zarr axes/scales/translations.
        link = self.viewer_url + "#!" + quote(json.dumps(state, separators=(",", ":")), safe="")
        payload = dict(state, ng_link=link)
        fs, destination = fsspec.core.url_to_fs(str(self.output_json), skip_instance_cache=True)
        if fs.protocol in ("file", "local", ("file", "local")):
            Path(destination).parent.mkdir(parents=True, exist_ok=True)
        with fs.open(destination, "w") as handle:
            json.dump(payload, handle, indent=2)
        if not calibrated:
            print("Neuroglancer uses the array's coordinates; no OME multiscale calibration was found.", flush=True)
        print(f"Neuroglancer state: {self.output_json}", flush=True)
        print(f"Neuroglancer link: {link}", flush=True)
        return {"ng_link": link, "json_path": str(self.output_json)}
