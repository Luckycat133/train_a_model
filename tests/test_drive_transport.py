"""Real Google SDK/httplib2 requests against a loopback resumable-upload server.

These tests require requirements-drive.txt and perform no Google requests.
"""
import hashlib
import importlib.util
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

try:
    from google.auth.credentials import AnonymousCredentials
    import google_auth_httplib2
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
    import httplib2
except ModuleNotFoundError as exc:
    import pytest

    pytest.skip(f"optional Drive SDK dependency missing: {exc}", allow_module_level=True)
import pytest

spec = importlib.util.spec_from_file_location('drive_transport_test',
    Path(__file__).resolve().parents[1] / 'scripts/drive_checkpointing.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.fixture
def server(monkeypatch):
    # No process proxy or real credentials may redirect this loopback test.
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy'):
        monkeypatch.delenv(key, raising=False)
    state = dict(data=bytearray(), ranges=[], fail=False, fail_once=False, redirects=0)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def reply(self, code, body=b'', **headers):
            self.send_response(code)
            self.send_header('Content-Length', str(len(body)))
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)
        def do_POST(self):
            self.rfile.read(int(self.headers.get('Content-Length', 0)))
            self.reply(200, Location=state['url']+'/session')
        def do_PUT(self):
            body=self.rfile.read(int(self.headers['Content-Length']))
            state['ranges'].append(self.headers['Content-Range'])
            if state['fail_once']:
                state['fail_once'] = False
                self.reply(503, b'{"error":{"message":"retry this chunk"}}')
                return
            if state['fail']:
                self.reply(400, b'{"error":{"message":"upload rejected"}}')
                return
            if self.headers['Content-Range'].startswith('bytes */'):
                headers = {'Range':'bytes=0-'+str(len(state['data'])-1)} if state['data'] else {}
                self.reply(308, **headers)
                return
            state['data'].extend(body)
            end, total = self.headers['Content-Range'].split('/')
            last=int(end.split('-')[1])
            if last+1 < int(total):
                # Drive's 308 has Range, deliberately no Location redirect.
                self.reply(308, Range='bytes=0-'+str(last))
            else:
                self.reply(200, json.dumps({'id':'complete'}).encode(), **{'Content-Type':'application/json'})
        def do_GET(self):
            if self.path == '/redirect':
                state['redirects']+=1
                self.reply(302, Location=state['url']+'/final')
            else:
                self.reply(200, b'redirect preserved')
    httpd=ThreadingHTTPServer(('127.0.0.1',0), Handler)
    state['url']='http://127.0.0.1:'+str(httpd.server_port)
    thread=threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def request(service, server, tmp_path, chunk_bytes=256*1024):
    # Small loopback payloads exercise final non-aligned chunks and 308s without
    # a real-cloud large-file transfer or any performance assertion.
    data=b'a'*chunk_bytes+b'b'*chunk_bytes+b'c'*17
    path=tmp_path/'transport.bin'
    path.write_bytes(data)
    store=module.DriveCheckpointStore(service,'folder','loopback',tmp_path/'journal',chunk_bytes=chunk_bytes)
    upload=store._media(path)
    result=service.files().create(body={'name':'local-test'}, media_body=upload)
    result.uri=server['url']+'/init'
    return result, data


def test_raw_httplib_reproduces_missing_location(server,tmp_path):
    http=google_auth_httplib2.AuthorizedHttp(AnonymousCredentials(),http=httplib2.Http(timeout=120))
    service=build('drive','v3',http=http,cache_discovery=False)
    upload,_=request(service,server,tmp_path)
    with pytest.raises(httplib2.RedirectMissingLocation):
        upload.next_chunk(num_retries=0)
    assert len(server['ranges'])==1


@pytest.mark.parametrize('chunk_bytes',[256*1024,1024*1024,2*1024*1024])
def test_official_builder_allows_308_then_completes_multiple_chunks(server,tmp_path,chunk_bytes):
    service=module.build_drive_service(AnonymousCredentials())
    upload,data=request(service,server,tmp_path,chunk_bytes)
    response=None
    progress=[]
    while response is None:
        status,response=upload.next_chunk(num_retries=0)
        if status is not None:
            progress.append(status.resumable_progress)
    assert response=={'id':'complete'}
    assert bytes(server['data'])==data
    assert len(server['ranges'])==3
    assert progress==[chunk_bytes,2*chunk_bytes]
    assert hashlib.sha256(server['data']).digest()==hashlib.sha256(data).digest()
    assert server['ranges']==[f'bytes 0-{chunk_bytes-1}/{len(data)}',
        f'bytes {chunk_bytes}-{2*chunk_bytes-1}/{len(data)}',
        f'bytes {2*chunk_bytes}-{len(data)-1}/{len(data)}']


def test_builder_keeps_other_redirects_tls_validation_and_timeout(server):
    service=module.build_drive_service(AnonymousCredentials(),timeout=37)
    http=service._http.http
    assert http.timeout==37
    assert http.disable_ssl_certificate_validation is False
    assert http.follow_redirects is True
    assert 308 not in http.redirect_codes
    assert {301,302,303,307} <= http.redirect_codes
    response,body=service._http.request(server['url']+'/redirect')
    assert response.status==200 and body==b'redirect preserved'
    assert server['redirects']==1


def test_real_upload_rejection_does_not_advance_to_next_chunk(server,tmp_path):
    server['fail']=True
    service=module.build_drive_service(AnonymousCredentials())
    upload,_=request(service,server,tmp_path)
    with pytest.raises(HttpError,match='upload rejected'):
        upload.next_chunk(num_retries=0)
    assert len(server['ranges'])==1 and not server['data']


def test_transient_chunk_retry_repeats_same_range_without_duplicate_bytes(server,tmp_path):
    server['fail_once']=True
    service=module.build_drive_service(AnonymousCredentials(),timeout=3)
    upload,data=request(service,server,tmp_path)
    upload._sleep=lambda seconds: None
    upload._rand=lambda: 0
    response=None
    while response is None:
        _,response=upload.next_chunk(num_retries=1)
    assert response=={'id':'complete'} and bytes(server['data'])==data
    assert len(server['ranges'])==4 and server['ranges'][0]==server['ranges'][1]
    assert hashlib.md5(server['data']).digest()==hashlib.md5(data).digest()
