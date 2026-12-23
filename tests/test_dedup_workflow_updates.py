import json
from io import BytesIO
from pathlib import Path
from PIL import Image
import run_vlm_library_pipeline as pipeline
from viewer import _context_thumbnail


def test_full_workflow_annotates_then_reclassifies_and_builds(monkeypatch):
    commands=[]
    monkeypatch.setattr(pipeline.sys,'argv',['pipeline','--classify-existing'])
    monkeypatch.setattr(pipeline,'preserve_existing_tree_fingerprint_baseline',lambda:None)
    monkeypatch.setattr(pipeline,'run_stage',lambda command,*args:commands.append(command))
    pipeline.main()
    assert [Path(c[1]).name for c in commands]==['stage3_attribute.py','classify_fixed_tree.py']
    assert '--force' not in commands[0]


def test_existing_eight_percent_crop_is_expanded_from_scene_to_ten_percent(tmp_path):
    # Original target is 100x100, stored crop has only 8 pixels of context per side.
    Image.new('RGB',(200,200),(200,200,200)).save(tmp_path/'scene.png')
    Image.new('RGB',(116,116),(200,200,200)).save(tmp_path/'crop.png')
    mask=Image.new('L',(116,116));mask.paste(255,(8,8,108,108));mask.save(tmp_path/'mask.png')
    out=Image.open(BytesIO(_context_thumbnail(str(tmp_path/'crop.png'),str(tmp_path/'mask.png'),0,0,
                           str(tmp_path/'scene.png'),(42,42,158,158),0)))
    assert out.size==(120,120)
    assert abs(out.getpixel((2,60))[0]-80)<3
    assert out.getpixel((60,60))[0]>195
