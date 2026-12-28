# PZA's Kenshi Motion Lab - the live studio server only answers this PC's own pages: Host and Origin are checked and
# the request body is capped. No game files, no browser.
# Author: PZA. GPLv3.   python tests/test_web_studio.py
import http.client, json, os, sys, threading
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from motionlab import web_studio as ws

fails = []
def ok(c, msg):
    print(('PASS ' if c else 'FAIL ') + msg)
    if not c: fails.append(msg)

# 1. the rule itself
P = 8765
A = lambda method, **h: ws.request_allowed(method, {k.replace('_', '-'): v for k, v in h.items()}, P)
ok(A('GET', Host='127.0.0.1:8765')[0] and A('GET', Host='localhost:8765')[0] and A('GET', Host='[::1]:8765')[0], 'its own names are let in')
ok(A('GET', Host='evil.example:8765')[:2] == (False, 403), 'another name pointed at this PC (DNS rebinding) is turned away')
ok(A('GET', Host='127.0.0.1:9999')[:2] == (False, 403) and A('GET')[:2] == (False, 403), 'a wrong port or no Host is turned away')
ok(A('POST', Host='127.0.0.1:8765', Content_Length='2')[0], 'a POST with no Origin (a script on this PC) is let in')
ok(A('POST', Host='127.0.0.1:8765', Origin='http://127.0.0.1:8765', Content_Length='2')[0], "a POST from the studio's own page is let in")
ok(A('POST', Host='127.0.0.1:8765', Origin='https://evil.example', Content_Length='2')[:2] == (False, 403), "a POST from another site's page is turned away")
ok(A('POST', Host='127.0.0.1:8765', Origin='null', Content_Length='2')[:2] == (False, 403), 'a POST from a sandboxed page (Origin null) is turned away')
ok(A('POST', Host='127.0.0.1:8765', Origin='http://127.0.0.1:9999', Content_Length='2')[:2] == (False, 403), 'a POST from another local port is turned away')
ok(A('GET', Host='127.0.0.1:8765', Sec_Fetch_Site='cross-site')[:2] == (False, 403), 'a cross-site GET is turned away')
ok(A('POST', Host='127.0.0.1:8765', Content_Length=str(ws.MAX_POST_BYTES + 1))[:2] == (False, 413), 'a body over the cap is refused (413)')
ok(A('POST', Host='127.0.0.1:8765')[:2] == (False, 411) and A('POST', Host='127.0.0.1:8765', Content_Length='-5')[:2] == (False, 400), 'a POST needs a sane Content-Length')

# 2. the running server
httpd = ws.build_studio_server(port=0)
port = httpd.server_address[1]
th = threading.Thread(target=httpd.serve_forever, daemon=True); th.start()

def call(method, path, body=None, **headers):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=20)
    c.putrequest(method, path, skip_host=True)
    hs = {'Host': '127.0.0.1:%d' % port}; hs.update({k.replace('_', '-'): v for k, v in headers.items()})
    raw = body if isinstance(body, bytes) else (json.dumps(body).encode('utf-8') if body is not None else None)
    if raw is not None and 'Content-Length' not in hs: hs['Content-Length'] = str(len(raw))
    for k, v in hs.items():
        if v is not None: c.putheader(k, v)
    c.endheaders()
    if raw is not None: c.send(raw)
    r = c.getresponse(); out = r.status, r.read(); c.close()
    return out

try:
    st, raw = call('GET', '/api/health')
    ok(st == 200 and json.loads(raw).get('ok') is True, 'GET /api/health answers (%d)' % st)
    ok(call('GET', '/api/health', Host='evil.example:%d' % port)[0] == 403, 'GET under a foreign Host: 403')
    ok(call('GET', '/api/scene?id=0', Sec_Fetch_Site='cross-site')[0] == 403, 'cross-site GET /api/scene: 403')
    st, raw = call('POST', '/api/synthesize', {'spec': {}}, Origin='https://evil.example')
    ok(st == 403 and json.loads(raw).get('error') == 'origin_not_allowed', "POST /api/synthesize from another site's page: 403 (%d)" % st)
    ok(call('POST', '/api/package_mod', {}, Origin='https://evil.example')[0] == 403, "POST /api/package_mod from another site's page: 403")
    got = [call('POST', '/api/synthesize', {'spec': {}, 'pad': 'x' * 200000}, Origin='https://evil.example')[0] for _ in range(40)]
    ok(got == [403] * 40, 'the refusal always arrives, also with a body behind it (40 of 40)')
    st, raw = call('POST', '/api/telemetry', b'', Content_Length=str(ws.MAX_POST_BYTES + 1))
    ok(st == 413, 'a body announced over the cap is refused before it is read: %d' % st)
    st, raw = call('POST', '/api/telemetry', b'{not json', Origin='http://127.0.0.1:%d' % port)
    ok(st == 400, "bad JSON from the studio's own page: 400, the server stays up (%d)" % st)
    st, raw = call('POST', '/api/telemetry', {'glb_b64': ''}, Origin='http://localhost:%d' % port)
    ok(st in (200, 400), 'a POST from its own page reaches the endpoint (%d)' % st)
    ok(call('GET', '/api/health')[0] == 200, 'the server still answers after the refusals')
finally:
    httpd.shutdown(); httpd.server_close()

print('\n%d failed' % len(fails) if fails else '\nall passed')
sys.exit(1 if fails else 0)
