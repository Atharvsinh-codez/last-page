import base64
import json
from pathlib import Path
import subprocess

root=Path(__file__).resolve().parent
dest=root/'reels'
film=dest/'the-last-page.mp4'
page=root/'the-last-page.html'
cuts=[0,7,14,18,25,32,39,44,52,60]

def probe(path):
    info=subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(path)])
    return json.loads(info)['streams']

def join():
    names=[]
    for i in range(1,10):
        reel=dest/f'{i}.mp4'
        track,=probe(reel)
        assert int(track['nb_frames'])==(cuts[i]-cuts[i-1])*24
        assert (track['width'],track['height'],track['avg_frame_rate'])==(2048,1152,'24/1')
        names.append(f"file '{reel.name}'\n")
    order=dest/'edit.ffconcat'
    order.write_text('ffconcat version 1.0\n'+''.join(names),encoding='ascii')
    subprocess.run(['ffmpeg','-loglevel','error','-y','-f','concat','-safe','1','-i',str(order),
                    '-i',str(root/'score.wav'),'-map','0:v','-map','1:a','-c:v','copy','-c:a','aac',
                    '-b:a','192k','-metadata','title=The Last Page','-movflags','+faststart',str(film)],check=True)
    v,a=probe(film)
    assert int(v['nb_frames'])==1440 and float(v['duration'])==60
    assert a['channels']==2 and float(a['duration'])==60
    print('video',v['width'],v['height'],v['avg_frame_rate'],v['nb_frames'],v['duration'])
    print('audio',a['codec_name'],a['channels'],a['sample_rate'],a['duration'])

def embed():
    start="""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#000000">
<title>The Last Page — Astra 6.3</title>
<style>
*{box-sizing:border-box}
html,body{height:100%;margin:0;background:#000;overflow:hidden}
body{display:grid;place-items:center}
video{width:100%;height:100%;object-fit:contain;position:absolute;inset:0;cursor:none}
button{position:relative;padding:0;width:68px;height:68px;border:1px solid #e6dfcd80;border-radius:50%;background:#0006;color:#efe8d8;cursor:pointer;transition:border-color .2s}
button::after{content:'';display:block;margin:auto;width:17px;height:20px;transform:translateX(2px);background:currentColor;clip-path:polygon(0 0,100% 50%,0 100%)}
button:focus-visible,button:hover{border-color:#efe8d8;outline-offset:6px}
</style></head><body>
<video playsinline preload="auto" disablepictureinpicture aria-label="The Last Page" src="data:video/mp4;base64,"""
    end=""""></video>
<button type="button" aria-label="Play The Last Page"></button>
<script>
const screenFilm=document.querySelector('video'), start=document.querySelector('button');
async function play(){
  if(screenFilm.ended) screenFilm.currentTime=0;
  start.hidden=true;
  try{await screenFilm.play()}catch{start.hidden=false}
}
function toggle(){if(screenFilm.paused)play();else screenFilm.pause()}
start.addEventListener('click',play);
screenFilm.addEventListener('click',toggle);
screenFilm.addEventListener('pause',()=>{start.hidden=false});
screenFilm.addEventListener('playing',()=>{start.hidden=true});
screenFilm.addEventListener('ended',()=>{start.hidden=false});
document.addEventListener('keydown',e=>{
  if(e.code==='Space'||e.code==='Enter'){
    e.preventDefault();
    if(!e.repeat)toggle();
  }
});
</script></body></html>"""
    with page.open('wb') as out,film.open('rb') as media:
        out.write(start.encode())
        while block:=media.read(3*1024*1024):
            out.write(base64.b64encode(block))
        out.write(end.encode())
    print(page.name,page.stat().st_size)

if __name__=='__main__':
    join()
    embed()
