from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
import sqlite3,json,os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
class Handler(SimpleHTTPRequestHandler):
 def do_GET(self):
  path=self.path.split('?',1)[0]
  if path=='/api/progress':
   with sqlite3.connect('progress.db') as db:
    db.execute('CREATE TABLE IF NOT EXISTS progress (id INTEGER PRIMARY KEY, state TEXT)')
    row=db.execute('SELECT state FROM progress WHERE id=1').fetchone()
   self.send_json(json.loads(row[0]) if row else {})
  elif path in ('/','/index.html'): self.serve_index()
  else: super().do_GET()
 def serve_index(self):
  data=open('index.html','rb').read().replace(b'<script src="data.js"></script>',b'<script src="data.js"></script><script>window.__FORGE_BACKUP__=1</script>',1)
  self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
 def send_json(self,data):
  self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(json.dumps(data).encode())
 def do_POST(self):
  if self.path!='/api/progress': self.send_error(404); return
  try:
   n=int(self.headers.get('Content-Length',0)); assert 0<n<100000
   data=json.loads(self.rfile.read(n)); assert isinstance(data,dict)
   with sqlite3.connect('progress.db') as db:
    db.execute('CREATE TABLE IF NOT EXISTS progress (id INTEGER PRIMARY KEY, state TEXT)'); db.execute('INSERT OR REPLACE INTO progress VALUES (1,?)',(json.dumps(data),))
   self.send_json({'ok':True})
  except Exception: self.send_error(400)
if __name__=='__main__': ThreadingHTTPServer(('127.0.0.1',8000),Handler).serve_forever()
