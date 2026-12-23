import errno
import os
from pathlib import Path
import stage4_dedup as stage


def test_unchanged_image_is_shared_but_changed_source_is_copied(tmp_path):
    source=tmp_path/'source.jpg';old=tmp_path/'old.jpg';new=tmp_path/'new.jpg'
    source.write_bytes(b'original image');old.write_bytes(source.read_bytes())
    stage._copy_library_image(source,new,old,{})
    assert new.stat().st_ino==old.stat().st_ino and new.read_bytes()==source.read_bytes()
    source.write_bytes(b'changed image!')
    assert old.read_bytes()==b'original image' and new.read_bytes()==b'original image'
    changed=tmp_path/'changed.jpg'
    stage._copy_library_image(source,changed,old,{})
    assert changed.stat().st_ino!=old.stat().st_ino and changed.stat().st_ino!=source.stat().st_ino
    assert changed.read_bytes()==b'changed image!'


def test_new_image_does_not_share_mutable_tracking_source(tmp_path):
    source=tmp_path/'source.jpg';source.write_bytes(b'source image')
    target=tmp_path/'target.jpg'
    stage._copy_library_image(source,target,tmp_path/'missing.jpg',{})
    assert source.stat().st_ino!=target.stat().st_ino
    source.write_bytes(b'retracked')
    assert target.read_bytes()==b'source image'


def test_hardlink_not_supported_falls_back_to_copy(tmp_path,monkeypatch):
    source=tmp_path/'source';old=tmp_path/'old';new=tmp_path/'new'
    source.write_bytes(b'image');old.write_bytes(b'image')
    monkeypatch.setattr(os,'link',lambda *a:(_ for _ in ()).throw(OSError(errno.EXDEV,'different filesystem')))
    stage._copy_library_image(source,new,old,{})
    assert new.read_bytes()==source.read_bytes() and new.stat().st_ino!=old.stat().st_ino
