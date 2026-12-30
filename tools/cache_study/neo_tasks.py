"""Small deterministic execution suite. No generated shell or host file access."""
import sqlite3,json,re,random

SQL=[
('List unique teams in ascending order.','select distinct team from jobs order by team'),
('List ids of open jobs costing more than 20, smallest id first.',"select id from jobs where status='open' and cost>20 order by id"),
('For every team return team and total cost, sorted by team.','select team,sum(cost) from jobs group by team order by team'),
('Return the second highest distinct cost, or no rows if absent.','select distinct cost from jobs order by cost desc limit 1 offset 1'),
('Return team and count of closed jobs, only for teams with at least two closed jobs. Sort by team.',"select team,count(*) from jobs where status='closed' group by team having count(*)>=2 order by team"),
('Return id of every job tied for highest cost in its team. Order by id.','select id from jobs j where cost=(select max(cost) from jobs where team=j.team) order by id'),
('For every team return team and number of open jobs, including zero. Sort by team.',"select team,sum(status='open') from jobs group by team order by team"),
('Return id and cumulative cost by ascending id, restarting at each team. Sort output by id.','select id,sum(cost) over(partition by team order by id) from jobs order by id'),
('List teams without open jobs once each in team order.',"select team from jobs group by team having sum(status='open')=0 order by team"),
('List id and cost for the three cheapest jobs ordered by cost then id.','select id,cost from jobs order by cost,id limit 3'),
('List ids of jobs costing more than the average for their own team. Order by id.','select id from jobs j where cost>(select avg(cost) from jobs where team=j.team) order by id'),
('Group by cost and return cost and its frequency for duplicated costs, most frequent first then smallest cost.','select cost,count(*) from jobs group by cost having count(*)>1 order by count(*) desc,cost')]
MATH=[
('A price of 120 rises 25 percent then drops 20 percent. Final price?',120),
('A 180 m train crosses a pole in 12 seconds. Seconds needed to fully cross a 270 m bridge?',30),
('How many integers from 1 through 100 are divisible by 3 or 5?',47),
('Three consecutive odd integers total 111. Largest?',39),
('Seven people each shake hands with every other person once. How many handshakes?',21),
('A fills a tank in 6 hours and B in 3 hours. How many minutes together?',120),
('You have 14 coins, all quarters and dimes, worth 245 cents. Number of quarters?',7),
('A cube painted on the outside is cut into 64 equal cubes. How many have exactly two painted faces?',24),
('What is the smallest positive integer divisible by 8, 12 and 18?',72),
('A clock reads 3:30. Smaller angle between the hands in degrees?',75),
('A drawer holds red, blue and white socks. Minimum blind draws guaranteed to get three of one color if each color is plentiful?',7),
('A number doubles, then increases by 9, then halves to become 23.5. Original number?',19)]
TOOLS=[
('uppercase the value','maple','MAPLE'),('reverse the character order','stressed','desserts'),
('add the two integers','17 38','55'),('sort these words alphabetically separated by spaces','pear kiwi lime','kiwi lime pear'),
('replace every red with blue','red pen red','blue pen blue'),('extract only the digits','ab48q2','482'),
('count the comma-separated items','ant,bat,cat,cow','4'),('multiply the two integers','13 7','91'),
('lowercase the value','APRIL','april'),('return only the final word','one two delta','delta'),
('remove every hyphen','a-b-c-9','abc9'),('choose the largest integer','12 81 42 9','81')]

def query_ok(answer,ref):
    q=re.sub(r'^\s*```\w*\s*|\s*```\s*$','',answer,flags=re.I).strip()
    if not re.match(r'^(select|with)\b',q,re.I) or len(q)>1500:return False
    for seed in range(5):
        rng=random.Random(seed)
        db=sqlite3.connect(':memory:')
        try:
            db.execute('create table jobs(id integer primary key,team text,status text,cost integer)')
            db.executemany('insert into jobs values(?,?,?,?)',[(j,rng.choice('ABC'),rng.choice(['open','closed']),rng.choice([5,12,20,21,40,60])) for j in range(1,[1,2,8,18,30][seed])]+[(51,'Z','closed',30),(52,'Z','closed',30)])
            expected=db.execute(ref).fetchall()
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH,100000)
            db.setlimit(sqlite3.SQLITE_LIMIT_VDBE_OP,10000)
            db.set_authorizer(lambda op,a,b,c,d: sqlite3.SQLITE_OK if op in (sqlite3.SQLITE_SELECT,sqlite3.SQLITE_READ) or (op==sqlite3.SQLITE_FUNCTION and b in ('avg','count','max','sum','min','coalesce','ifnull','row_number','rank','dense_rank','round','iif','total')) else sqlite3.SQLITE_DENY)
            ticks=iter(range(200))
            db.set_progress_handler(lambda:next(ticks,None) is None,1000)
            if db.execute(q).fetchmany(100)!=expected:return False
        except (sqlite3.Error,MemoryError):return False
        finally:db.close()
    return True

def declaration(name,keys,desc):
    return dict(name=name,description=desc,type='function',parameters=dict(type='object',properties={k:dict(type='string') for k in keys},required=keys))
DECL=[declaration('read_file',['path'],'Read a text file.'),declaration('write_file',['path','content'],'Save text to a file.')]
def prompt(kind,i):
    prefix=''
    if kind=='sql':
        q='SQLite table jobs(id INTEGER PRIMARY KEY, team TEXT, status TEXT, cost INTEGER). Status is open or closed. '+SQL[i][0]+' Return one SQL query only, no explanation.'
    elif kind=='reason':
        q=MATH[i][0]+' You may show your work. Put just the final integer on the last line.'
    else:
        prefix='<|message_system|>tool_declare<|content_xml|>'+json.dumps(DECL,sort_keys=True,separators=(',',':'))+'<|end_message|>'
        q=f'Read input{i}.txt, '+TOOLS[i][0]+f', and write just the result to output{i}.txt. Use the file tools.'
    return prefix+'<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>'+q

def grade(kind,i,answer):
    if kind=='sql':return query_ok(answer,SQL[i][1])
    return bool(re.fullmatch(r'\s*'+str(MATH[i][1])+r'\.?\s*',answer.strip().split('\n')[-1]))

def execute(i,text,state):
    name,sep,args=text.partition('<|content_invoke_tool_json|>')
    if not sep:raise ValueError('missing call')
    obj=json.loads(args)
    if not isinstance(obj,dict) or name.strip()!=obj.get('name') or not isinstance(obj.get('args'),dict): raise ValueError('bad call')
    a=obj['args']
    if obj['name']=='read_file' and a.get('path')==f'input{i}.txt':
        state['read']=True
        return obj['name'],{'content':TOOLS[i][1]}
    if obj['name']=='write_file' and a.get('path')==f'output{i}.txt' and state.get('read') and isinstance(a.get('content'),str):
        state['written']=a['content']
        return obj['name'],{'ok':True}
    raise ValueError('wrong operation')
