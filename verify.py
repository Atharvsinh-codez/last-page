import base64
import subprocess
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from assemble import page,film,cuts

def check_stream():
    html=page.read_bytes()
    payload=html.split(b'data:video/mp4;base64,',1)[1].split(b'"',1)[0]
    assert base64.b64decode(payload,validate=True)==film.read_bytes()
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(film),'-f','null','-'],check=True)
    frames=cv.VideoCapture(str(film))
    r=np.random.default_rng(5505)
    picked=[int(r.integers((a+1.2)*24,(b-.5)*24)) for a,b in zip(cuts,cuts[1:])]
    print('Seeded samples:',picked)
    samples=[]
    target=Path('audit')
    target.mkdir(exist_ok=True)
    for i in range(1440):
        ok,a=frames.read()
        assert ok and a.shape==(1152,2048,3)
        if i in (0,1439):assert a.mean()<2
        if 60<=i<1420:assert a.mean()>8
        if i in picked:
            samples.append(cv.resize(a,(640,360),interpolation=cv.INTER_AREA))
        if i in [98,305,368,556,639,856,984,1113,1393]:
            x,y={98:(1110,138),305:(549,702),368:(690,320),556:(915,301),639:(611,330),
                 856:(790,330),984:(167,480),1113:(845,273),1393:(1354,535)}[i]
            cv.imwrite(f'audit/film-{i}.png',a[y:y+450,x:x+600])
    assert not frames.read()[0]
    frames.release()
    Image.fromarray(np.vstack([np.hstack(samples[j:j+3]) for j in range(0,9,3)])[:,:,::-1]).save(target/'film.jpg',quality=96)

def browser():
    with sync_playwright() as p:
        b=p.chromium.launch(channel='chrome',headless=True)
        ctx=b.new_context(offline=True,viewport={'width':1280,'height':800})
        tab=ctx.new_page()
        errs=[]
        net=[]
        tab.on('pageerror',lambda e:errs.append(str(e)))
        tab.on('request',lambda q:net.append(q.url[:64]) if q.url.startswith('http') else None)
        tab.goto(page.as_uri(),timeout=90000)
        tab.wait_for_function('screenFilm.readyState>=2')
        assert tab.locator('button:visible').count()==1
        assert tab.evaluate('screenFilm.paused && !screenFilm.controls && screenFilm.duration===60 && !screenFilm.muted')
        tab.screenshot(path='audit/player.png')
        tab.locator('button').click()
        tab.wait_for_function('screenFilm.currentTime>.5 && !screenFilm.paused && start.hidden')
        tab.keyboard.press('Space')
        tab.wait_for_function('screenFilm.paused && !start.hidden')
        tab.keyboard.press('Space')
        tab.wait_for_function('!screenFilm.paused && start.hidden')
        tab.evaluate('screenFilm.playbackRate=2')
        tab.wait_for_function('screenFilm.currentTime>46.2',timeout=65000)
        tab.screenshot(path='audit/playback.png')
        tab.wait_for_function('screenFilm.ended && !start.hidden',timeout=30000)
        stats=tab.evaluate("""()=>({w:screenFilm.videoWidth,h:screenFilm.videoHeight,
        time:screenFilm.duration,video:screenFilm.webkitVideoDecodedByteCount,
        audio:screenFilm.webkitAudioDecodedByteCount,error:screenFilm.error,
        frames:screenFilm.getVideoPlaybackQuality().totalVideoFrames})""")
        print('Offline Chrome',stats)
        assert stats['audio']>0 and stats['video']>0 and not stats['error']
        assert not errs and not net,(errs,net)
        tab.locator('button').click()
        tab.wait_for_function('screenFilm.currentTime>0 && screenFilm.currentTime<3 && !screenFilm.paused')
        print('Play, pause, resume, end, replay OK; no network requests')
        b.close()

if __name__=='__main__':
    check_stream()
    browser()
