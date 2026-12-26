"""python test_grib_index.py: _get survives an outage, and still gives up in the end."""

import urllib.error
from unittest import mock

import grib_index

URL = "https://example.test/f"
DOWN = OSError(101, "Network is unreachable")


def get(*outcomes):
    """Run _get against scripted outcomes: an exception, or an HTTP status."""
    grib_index._local.conns = {}
    conn = mock.Mock()
    conn.getresponse.side_effect = [
        o if isinstance(o, Exception) else mock.Mock(status=o, reason="", headers={}, read=lambda: b"ok") for o in outcomes
    ]
    with mock.patch("http.client.HTTPSConnection", return_value=conn), mock.patch("time.sleep") as sleep:
        try:
            result = grib_index._get(URL, 0, 1)
        except (OSError, urllib.error.HTTPError) as e:
            result = e
    return result, [c.args[0] for c in sleep.call_args_list]


assert get(206) == (b"ok", [])
assert get(DOWN, DOWN, DOWN, 503, 206) == (b"ok", [0, 5, 15, 30])
assert get(*[DOWN] * 6) == (DOWN, [0, 5, 15, 30, 60])
err, waits = get(*[503] * 6)
assert err.code == 503 and len(waits) == 5
err, waits = get(404)  # a missing file is not an outage
assert err.code == 404 and waits == []
print("ok")
