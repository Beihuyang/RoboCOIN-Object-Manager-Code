"""Recoverable file transactions and bounded, differential reviewer undo records."""
import gzip
import hashlib
import json
import os
import shutil
import uuid
from copy import deepcopy
from pathlib import Path


def read_json(path, kind='json'):
    path=Path(path)
    if not path.exists():return None
    text=path.read_text()
    return [json.loads(line) for line in text.splitlines() if line.strip()] if kind=='jsonl' else json.loads(text)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def difference(before,after):
    if before==after:return None
    if isinstance(before,dict) and isinstance(after,dict):
        changes={}
        for key in before.keys()|after.keys():
            if key not in before:changes[key]={'replace':[False,None,True,after[key]]}
            elif key not in after:changes[key]={'replace':[True,before[key],False,None]}
            else:
                delta=difference(before[key],after[key])
                if delta:changes[key]=delta
        return {'map':changes}
    if isinstance(before,list) and isinstance(after,list):
        for key in ('id','instance_id'):
            if before or after:
                if all(isinstance(v,dict) and key in v for v in before+after):
                    a={v[key]:v for v in before};b={v[key]:v for v in after}
                    if len(a)!=len(before) or len(b)!=len(after):continue
                    return {'rows':key,'values':difference(a,b),
                            'order':None if [v[key] for v in before]==[v[key] for v in after] else [[v[key] for v in before],[v[key] for v in after]]}
    return {'replace':[True,before,True,after]}


def apply_difference(value,delta,reverse=False):
    if delta is None:return deepcopy(value)
    if 'replace' in delta:return deepcopy(delta['replace'][1 if reverse else 3])
    if 'rows' in delta:
        key=delta['rows'];old={v[key]:v for v in value}
        result=apply_difference(old,delta['values'],reverse)
        order=delta['order'][0 if reverse else 1] if delta['order'] is not None else [v[key] for v in value]
        return [result[i] for i in order]
    result=deepcopy(value)
    for key,change in delta['map'].items():
        if 'replace' in change and not change['replace'][0 if reverse else 2]:result.pop(key,None)
        else:result[key]=apply_difference(result.get(key),change,reverse)
    return result


def atomic_bytes(path,content):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.txn-'+uuid.uuid4().hex)
    try:
        with temporary.open('wb') as output:
            output.write(content);output.flush();os.fsync(output.fileno())
        os.replace(temporary,path)
        fd=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:temporary.unlink(missing_ok=True)


def json_bytes(value,kind='json'):
    if kind=='jsonl':return ''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in value).encode()
    return (json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode()


def read_record(path):
    with gzip.open(path,'rt',encoding='utf-8') as source:return json.load(source)


class FileTransaction:
    def __init__(self,root,undo_dir=None,limit=10):
        self.root=Path(root);self.id=uuid.uuid4().hex;self.directory=self.root/self.id
        self.undo_dir=Path(undo_dir) if undo_dir is not None else None
        self.limit=limit;self.action=None;self.callbacks=[];self.callback_errors=[]
        self.state={'version':2,'id':self.id,'status':'applying','changes':[],'moves':[],'created_files':[],'cleanup':[]}

    def flush(self):
        self.directory.mkdir(parents=True,exist_ok=True)
        atomic_bytes(self.directory/'journal.json',json_bytes(self.state))

    def write_json(self,path,value,kind='json',undoable=True):
        path=Path(path).resolve();before=read_json(path,kind)
        delta=difference(before,value)
        if delta is None:return
        self.state['changes'].append({'path':str(path),'kind':kind,'before':fingerprint(before),'after':fingerprint(value),'delta':delta,'undoable':undoable})
        self.flush()
        if value is None:path.unlink(missing_ok=True)
        else:atomic_bytes(path,json_bytes(value,kind))

    def remove(self,path):
        path=Path(path).resolve()
        if not path.exists():return
        target=self.directory/'assets'/str(len(self.state['moves']))
        target.parent.mkdir(parents=True,exist_ok=True)
        self.move(path,target)

    def move(self,source,target):
        source=Path(source).resolve();target=Path(target).resolve()
        if target.exists():raise RuntimeError('恢复目标已存在：'+str(target))
        target.parent.mkdir(parents=True,exist_ok=True)
        self.state['moves'].append([str(source),str(target)]);self.flush()
        os.replace(source,target)

    def install_file(self,source,target):
        source=Path(source);target=Path(target).resolve()
        if target.exists():self.remove(target)
        self.state['created_files'].append(str(target));self.flush()
        target.parent.mkdir(parents=True,exist_ok=True)
        temp=target.with_name(target.name+'.txn-'+self.id)
        try:
            shutil.copy2(source,temp)
            with temp.open('rb') as f:os.fsync(f.fileno())
            os.replace(temp,target)
        finally:temp.unlink(missing_ok=True)

    def undo(self,record):
        for path in reversed(record.get('created_files',[])):
            self.remove(path)
        for change in reversed(record['changes']):
            current=read_json(change['path'],change['kind'])
            if fingerprint(current)!=change['after']:
                raise RuntimeError('文件在此操作后被其他任务修改，拒绝覆盖：'+change['path'])
            self.write_json(change['path'],apply_difference(current,change['delta'],True),change['kind'])
        for source,target in reversed(record.get('moves',[])):
            self.move(target,source)

    def rollback(self):
        for path in reversed(self.state['created_files']):Path(path).unlink(missing_ok=True)
        for source,target in reversed(self.state['moves']):
            if Path(target).exists() and not Path(source).exists():
                Path(source).parent.mkdir(parents=True,exist_ok=True);os.replace(target,source)
        for change in reversed(self.state['changes']):
            current=read_json(change['path'],change['kind'])
            actual=fingerprint(current)
            if actual==change['before']:continue
            if actual!=change['after']:raise RuntimeError('事务恢复检测到外部修改：'+change['path'])
            before=apply_difference(current,change['delta'],True)
            if before is None:Path(change['path']).unlink(missing_ok=True)
            else:atomic_bytes(change['path'],json_bytes(before,change['kind']))
        if self.state.get('undo_file'):Path(self.state['undo_file']).unlink(missing_ok=True)
        shutil.rmtree(self.directory,ignore_errors=True)

    def commit(self):
        if not self.state['changes'] and not self.state['moves'] and not self.state['created_files']:
            self.state['status']='committed'
            self.run_callbacks()
            return
        if self.action and self.undo_dir is not None:
            from datetime import datetime,timezone
            path=self.undo_dir/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_'+self.id+'.json.gz')
            self.state['undo_file']=str(path);self.flush()
            record={**self.state,'changes':[c for c in self.state['changes'] if c.get('undoable',True)],'action':self.action,'transaction_dir':str(self.directory)}
            atomic_bytes(path,gzip.compress(json.dumps(record,ensure_ascii=False).encode(),compresslevel=1))
        self.state['status']='committed';self.flush()
        self.finish_cleanup()
        if self.undo_dir is not None:
            records=sorted(self.undo_dir.glob('*.json.gz'))
            for old in records[:-self.limit]:expire_record(old)
        self.run_callbacks()

    def run_callbacks(self):
        for fn in self.callbacks:
            try:fn()
            except Exception as exc:self.callback_errors.append(exc)

    def finish_cleanup(self):
        for record in self.state['cleanup']:expire_record(Path(record))
        if not self.state.get('undo_file') or not Path(self.state['undo_file']).exists() or not self.state['moves']:
            shutil.rmtree(self.directory,ignore_errors=True)


def expire_record(path):
    if not path.exists():return
    record=read_record(path)
    directory=record.get('transaction_dir')
    if directory:
        folder=Path(directory)
        if folder.name==record.get('id') and folder.parent.name in ('.edit_transactions','.library_transactions'):
            shutil.rmtree(folder,ignore_errors=True)
    path.unlink(missing_ok=True)


def recover(root):
    root=Path(root)
    if not root.exists():return
    for folder in sorted(root.iterdir()):
        journal=folder/'journal.json'
        if not journal.is_file():continue
        state=json.loads(journal.read_text())
        tx=FileTransaction(root);tx.id=folder.name;tx.directory=folder;tx.state=state
        if state['status']=='committed':tx.finish_cleanup()
        else:tx.rollback()
