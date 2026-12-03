"""Local desktop accounts, notebooks, labels and research experiments (separate from Django).

No account or password is sent to any remote server. The native workspace does not
impersonate Django users, and never modifies the Django database.
"""
from __future__ import annotations

from desktop_app.sqlite_session import transaction
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import secrets
import sqlite3
from .native_science import pair_features


PBKDF2_ITERATIONS = 600_000  # OWASP (2023) для PBKDF2-HMAC-SHA256; старі хеші посилюються при вході


def stamp() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


class WorkspaceMixin:
    def _workspace_init(self):
        with transaction(self.local_db) as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS local_users(id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL,
                    salt TEXT NOT NULL, password_hash TEXT NOT NULL, iterations INTEGER NOT NULL, created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS favorites(user_id INTEGER NOT NULL, record_uid TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, PRIMARY KEY(user_id,record_uid));
                CREATE TABLE IF NOT EXISTS projects(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL,
                    title TEXT NOT NULL, hypothesis TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS analysis_reports(id INTEGER PRIMARY KEY,user_id INTEGER NOT NULL,
                    project_id INTEGER, narrative TEXT NOT NULL, article TEXT NOT NULL, summary_json TEXT NOT NULL,
                    created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS pair_labels(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL,
                    uid_a TEXT NOT NULL, uid_b TEXT NOT NULL, label INTEGER NOT NULL, note TEXT NOT NULL,
                    created_at TEXT NOT NULL, UNIQUE(user_id,uid_a,uid_b));
                CREATE TABLE IF NOT EXISTS trained_models(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL,
                    model_json TEXT NOT NULL, metrics_json TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS active_models(user_id INTEGER PRIMARY KEY, model_id INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS law_editions(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL,
                    article TEXT NOT NULL, part TEXT NOT NULL, title TEXT NOT NULL,
                    statute_text TEXT NOT NULL, valid_from TEXT NOT NULL, valid_to TEXT NOT NULL,
                    source_url TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS local_audit(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL,
                    action TEXT NOT NULL, detail TEXT NOT NULL, created_at TEXT NOT NULL);
            ''')
            cols={r[1] for r in db.execute('PRAGMA table_info(search_history)')}
            if 'user_id' not in cols:
                db.execute('ALTER TABLE search_history ADD COLUMN user_id INTEGER NOT NULL DEFAULT 0')

    def add_law_edition(self, user_id:int, article:str, part:str, title:str, statute_text:str,
                        valid_from:str, valid_to:str, source_url:str):
        from .native_store import safe_url
        if not re.fullmatch(r'[0-9]{1,4}(?:-[0-9]{1,3})?',article.strip()):
            raise ValueError('Вкажи номер статті, наприклад 130 або 286-1.')
        if not title.strip() or not statute_text.strip() or not safe_url(source_url):
            raise ValueError('Потрібні назва, текст редакції та HTTP(S)-джерело.')
        for dt in [valid_from,valid_to]:
            if dt and not re.fullmatch(r'\d{4}-\d{2}-\d{2}',dt):
                raise ValueError('Дати у форматі РРРР-ММ-ДД.')
        if valid_from and valid_to and valid_from>valid_to:raise ValueError('Дата початку пізніше кінця.')
        with transaction(self.local_db) as db:
            identifier=db.execute('INSERT INTO law_editions(user_id,article,part,title,statute_text,valid_from,valid_to,source_url,created_at) '
                         'VALUES(?,?,?,?,?,?,?,?,?)', (user_id,article.strip(),part.strip(),title[:200],
                          statute_text[:30000],valid_from,valid_to,safe_url(source_url),stamp())).lastrowid
            db.execute('INSERT INTO local_audit(user_id,action,detail,created_at) VALUES(?,?,?,?)',
                       (user_id,'law_edition_added',str(identifier),stamp()))
            return identifier

    def law_editions(self, article:str='', on_date:str='') -> list[tuple]:
        query='SELECT id,article,part,title,valid_from,valid_to,source_url,statute_text FROM law_editions WHERE 1=1'
        args=[]
        if article:
            query+=' AND article=?';args.append(article)
        if on_date:
            query+=' AND (valid_from="" OR valid_from<=?) AND (valid_to="" OR valid_to>=?)'
            args.extend([on_date,on_date])
        query+=' ORDER BY valid_from DESC, id DESC LIMIT 300'
        with transaction(self.local_db) as db:return db.execute(query,args).fetchall()

    def audit_events(self, limit=100):
        with transaction(self.local_db) as db:
            return db.execute('SELECT created_at,action,detail FROM local_audit ORDER BY id DESC LIMIT ?', (limit,)).fetchall()

    def register_user(self, username: str, password: str) -> int:
        username=username.strip()
        if not re.fullmatch('[A-Za-z0-9_.-]{3,32}',username):
            raise ValueError('Логін: 3–32 символи (латиниця, цифри, _, ., -).')
        if len(password)<10 or len(password)>256:
            raise ValueError('Пароль має бути від 10 до 256 символів.')
        salt=secrets.token_bytes(24)
        iters=PBKDF2_ITERATIONS
        digest=hashlib.pbkdf2_hmac('sha256',password.encode('utf-8'),salt,iters).hex()
        try:
            with transaction(self.local_db) as db:
                cursor=db.execute('INSERT INTO local_users(username,salt,password_hash,iterations,created_at) VALUES(?,?,?,?,?)',
                        (username,salt.hex(),digest,iters,stamp()))
                db.execute('INSERT INTO local_audit(user_id,action,detail,created_at) VALUES(?,?,?,?)',
                           (cursor.lastrowid,'register','local profile',stamp()))
                return cursor.lastrowid
        except sqlite3.IntegrityError as exc:
            raise ValueError('Такий локальний акаунт уже існує.') from exc

    def login_user(self, username: str, password: str) -> int | None:
        with transaction(self.local_db) as db:
            row=db.execute('SELECT id,salt,password_hash,iterations FROM local_users WHERE username=?',
                           (username.strip(),)).fetchone()
        if row is None:
            # Avoid trivial user enumeration by doing comparable hash work.
            hashlib.pbkdf2_hmac('sha256',password.encode('utf-8'),b'unknown-user-salt',PBKDF2_ITERATIONS)
            return None
        digest=hashlib.pbkdf2_hmac('sha256',password.encode('utf-8'),bytes.fromhex(row[1]),int(row[3]))
        if not secrets.compare_digest(digest.hex(),row[2]):
            return None
        if int(row[3])<PBKDF2_ITERATIONS:
            # Прозоре посилення старого хешу (v19: 310 000 ітерацій) після успішного входу.
            salt=secrets.token_bytes(24)
            new=hashlib.pbkdf2_hmac('sha256',password.encode('utf-8'),salt,PBKDF2_ITERATIONS).hex()
            with transaction(self.local_db) as db:
                db.execute('UPDATE local_users SET salt=?,password_hash=?,iterations=? WHERE id=?',
                           (salt.hex(),new,PBKDF2_ITERATIONS,row[0]))
        return row[0]

    def add_favorite(self, user_id: int, uid: str, note: str = ''):
        with transaction(self.local_db) as db:
            db.execute('INSERT INTO favorites(user_id,record_uid,note,created_at) VALUES(?,?,?,?) '
                       'ON CONFLICT(user_id,record_uid) DO UPDATE SET note=excluded.note',
                       (user_id,uid,note[:5000],stamp()))

    def favorites(self, user_id: int) -> list[tuple]:
        with transaction(self.local_db) as db:
            return db.execute('SELECT record_uid,note,created_at FROM favorites WHERE user_id=? ORDER BY created_at DESC',(user_id,)).fetchall()

    def create_project(self, user_id: int, title: str, hypothesis: str) -> int:
        if not title.strip(): raise ValueError('Вкажи назву проєкту.')
        with transaction(self.local_db) as db:
            new_id=db.execute('INSERT INTO projects(user_id,title,hypothesis,created_at) VALUES(?,?,?,?)',
                              (user_id,title.strip()[:180],hypothesis.strip()[:5000],stamp())).lastrowid
            db.execute('INSERT INTO local_audit(user_id,action,detail,created_at) VALUES(?,?,?,?)',
                       (user_id,'project_created',str(new_id),stamp()))
            return new_id

    def projects(self, user_id: int) -> list[tuple]:
        with transaction(self.local_db) as db:
            return db.execute('SELECT id,title,hypothesis,created_at FROM projects WHERE user_id=? ORDER BY id DESC',(user_id,)).fetchall()

    def save_analysis(self, user_id: int, report, project_id: int | None = None) -> int:
        summary={'sample':report.corpus_count,'matches':report.matched_count,
                 'n':report.labelled_count,'verified':report.verified_count,
                 'distribution':list(report.distribution),'years':list(report.years),
                 'mode':report.mode,'match_uids':[m.record.uid for m in report.matches],
                 'warnings':list(report.warnings)}
        with transaction(self.local_db) as db:
            if project_id is not None and not db.execute('SELECT 1 FROM projects WHERE id=? AND user_id=?',(project_id,user_id)).fetchone():
                raise ValueError('Проєкт не належить поточному користувачу.')
            rid=db.execute('INSERT INTO analysis_reports(user_id,project_id,narrative,article,summary_json,created_at) '
                              'VALUES(?,?,?,?,?,?)',(user_id,project_id,report.narrative,report.article,
                                                     json.dumps(summary,ensure_ascii=False),stamp())).lastrowid
            db.execute('INSERT INTO local_audit(user_id,action,detail,created_at) VALUES(?,?,?,?)',
                       (user_id,'analysis_saved',str(rid),stamp()))
            return rid

    def saved_analyses(self, user_id: int) -> list[tuple]:
        with transaction(self.local_db) as db:
            return db.execute('SELECT id,created_at,narrative,article,summary_json FROM analysis_reports '
                              'WHERE user_id=? ORDER BY id DESC LIMIT 200',(user_id,)).fetchall()

    def label_pair(self, user_id: int, uid_a: str, uid_b: str, label: int, note: str = ''):
        if uid_a == uid_b: raise ValueError('Обери дві різні справи.')
        if label not in (0,1): raise ValueError('Розмітка: 0 або 1.')
        a,b=sorted((uid_a,uid_b))
        with transaction(self.local_db) as db:
            db.execute('INSERT INTO pair_labels(user_id,uid_a,uid_b,label,note,created_at) VALUES(?,?,?,?,?,?) '
                       'ON CONFLICT(user_id,uid_a,uid_b) DO UPDATE SET label=excluded.label,note=excluded.note,created_at=excluded.created_at',
                       (user_id,a,b,int(label),note[:3000],stamp()))

    def labels(self, user_id: int) -> list[tuple]:
        with transaction(self.local_db) as db:
            return db.execute('SELECT uid_a,uid_b,label,note FROM pair_labels WHERE user_id=? ORDER BY id',(user_id,)).fetchall()

    def train_experimental_model(self, user_id: int, records) -> dict:
        """Train a small transparent logistic similarity classifier, not an LLM.

        Test split by connected components of cases to guard against shared-case
        train/test leakage. If insufficient distinct groups, refuse to score.
        """
        labels=self.labels(user_id)
        lookup={r.uid:r for r in records if r.kind != 'DEMO'}
        available=[(a,b,y) for a,b,y,_ in labels if a in lookup and b in lookup]
        if len(available)<20 or {y for _,_,y in available}!={0,1}:
            raise ValueError('Потрібно щонайменше 20 розмічених пар обох класів із наявними справами.')
        # In presence of a densely connected component, an unbiased held-out
        # test set is impossible. Refuse instead of reporting contaminated metrics.
        parents={}
        def find(x):
            parents.setdefault(x,x)
            if parents[x]!=x: parents[x]=find(parents[x])
            return parents[x]
        for a,b,_ in available: parents[find(a)]=find(b)
        groups={}
        for a,b,y in available: groups.setdefault(find(a),[]).append((a,b,y))
        if len(groups)<4:
            raise ValueError('Для незалежного тесту потрібні щонайменше 4 групи пар без спільних справ.')
        # Deterministic partition with a reproducible seed.
        import random
        chunks=list(groups.values());random.Random(42).shuffle(chunks)
        train, test=[],[]
        for idx,g in enumerate(chunks):
            (test if idx%4==0 else train).extend(g)
        if len(train)<10 or len(test)<4 or {y for _,_,y in train}!={0,1}:
            raise ValueError('Розмітка не дозволяє коректно розділити train/test. Додай різноманітні приклади.')
        def vector(a,b): return (1.,*pair_features(lookup[a],lookup[b]))
        def sigmoid(x):
            import math
            return 1/(1+math.exp(-max(-35,min(35,x))))
        w=[0.,0.,0.,0.]
        for _ in range(350):
            grad=[0.]*4
            for a,b,y in train:
                x=vector(a,b)
                err=sigmoid(sum(wi*xi for wi,xi in zip(w,x)))-y
                for i in range(4):grad[i]+=err*x[i]
            for i in range(4): w[i]-=.35*(grad[i]/len(train)+(.01*w[i] if i else 0))
        predictions=[(int(sigmoid(sum(wi*xi for wi,xi in zip(w,vector(a,b))))>=.5),y) for a,b,y in test]
        tp=sum(p==1 and y==1 for p,y in predictions)
        fp=sum(p==1 and y==0 for p,y in predictions)
        fn=sum(p==0 and y==1 for p,y in predictions)
        result={'test_n':len(test),'train_n':len(train),'accuracy':sum(p==y for p,y in predictions)/len(predictions),
                'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None,
                'split':'connected-case-components, seed=42','status':'experimental, not deployed'}
        model={'weights':w,'features':['bias','same_article','same_part','fact_token_jaccard'],
               'version':1,'train_n':len(train)}
        with transaction(self.local_db) as db:
            mid=db.execute('INSERT INTO trained_models(user_id,model_json,metrics_json,created_at) VALUES(?,?,?,?)',
                    (user_id,json.dumps(model),json.dumps(result),stamp())).lastrowid
        return {'model_id':mid,**result}

    def models(self,user_id:int)->list[tuple]:
        with transaction(self.local_db) as db:
            return db.execute('SELECT id,created_at,metrics_json FROM trained_models WHERE user_id=? ORDER BY id DESC',(user_id,)).fetchall()

    def activate_model(self,user_id:int,model_id:int):
        with transaction(self.local_db) as db:
            if not db.execute('SELECT 1 FROM trained_models WHERE user_id=? AND id=?',(user_id,model_id)).fetchone():
                raise ValueError('Модель не знайдена.')
            db.execute('INSERT INTO active_models(user_id,model_id) VALUES(?,?) ON CONFLICT(user_id) DO UPDATE SET model_id=excluded.model_id',(user_id,model_id))

    def backup_local_db(self) -> Path:
        target=self.home/'backups'
        target.mkdir(parents=True,exist_ok=True)
        destination=target/f'native_records_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}.sqlite3'
        with transaction(self.local_db) as src, transaction(destination) as dst:
            src.backup(dst)
            assert dst.execute('PRAGMA quick_check').fetchone()[0]=='ok'
        ai_db=self.home/'autonomous_ai.sqlite3'
        if ai_db.is_file():
            ai_dest=target/f'autonomous_ai_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}.sqlite3'
            with transaction(ai_db) as src, transaction(ai_dest) as dst:
                src.backup(dst)
                assert dst.execute('PRAGMA quick_check').fetchone()[0]=='ok'
        return destination

    def audit_database(self) -> dict:
        with transaction(self.local_db) as db:
            integrity=db.execute('PRAGMA quick_check').fetchone()[0]
            records=db.execute('SELECT COUNT(*) FROM standalone_records').fetchone()[0]
            duplicates=db.execute('SELECT COUNT(*) FROM (SELECT case_number,decision_date,court,COUNT(*) AS n '
                 'FROM standalone_records WHERE case_number != "" GROUP BY case_number,decision_date,court HAVING n > 1)').fetchone()[0]
            missing_sources=db.execute('SELECT COUNT(*) FROM standalone_records WHERE source_url="" OR source_url IS NULL').fetchone()[0]
        return dict(integrity=integrity,records=records,duplicate_groups=duplicates,missing_sources=missing_sources)
