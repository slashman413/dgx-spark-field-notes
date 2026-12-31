"""Summarise one or more soak run dirs: summarize.py runs/k3 runs/k5 -> prints JSON per run and writes summary.json"""
import sys,json,glob,re,statistics as st,csv,os
for d in sys.argv[1:]:
    rows=[json.loads(l) for f in sorted(glob.glob(d+'/requests-w*.jsonl')) for l in open(f)]
    log=open(d+'/run.log').read()
    def series():
        cur=None
        for l in open(d+'/metrics-series.txt'):
            if l.startswith('@'):
                if cur: yield cur
                cur={'t':l[2:].strip()}
            else:
                m=re.match(r'vllm:(\w+?)(?:\{.*\})? ([\d.e+-]+)$',l.strip())
                if m and 'by_reason' not in m[1]: cur[m[1]]=float(m[2])
        if cur: yield cur
    S=[x for x in series() if 'generation_tokens_total' in x]
    def snap(f):
        r={}
        if os.path.exists(f):
            for l in open(f):
                m=re.match(r'vllm:(spec_decode_num_drafts_total|spec_decode_num_draft_tokens_total|spec_decode_num_accepted_tokens_total|generation_tokens_total|num_preemptions_total)\{.*\} ([\d.e+-]+)$',l.strip())
                if m:r[m[1]]=float(m[2])
        return r
    a=snap(d+'/metrics-start.txt'); e=snap(d+'/metrics-end.txt') or S[-1]
    D=lambda k:e.get(k,0)-a.get(k,0)
    acc=[]
    for x,y in zip(S,S[1:]):
        n=y['spec_decode_num_draft_tokens_total']-x['spec_decode_num_draft_tokens_total']
        if n>100: acc.append((y['spec_decode_num_accepted_tokens_total']-x['spec_decode_num_accepted_tokens_total'])/n)
    M=list(csv.reader(open(d+'/mem-samples.csv')))[1:]
    eng=[int(m) for r in M for m in re.findall(r'VLLM\S*\s+(\d+) MiB',r[3])]
    dur=re.search(r'LOAD END after (\d+)s',log)
    o={'run':d,'outcome':open(d+'/outcome.txt').read().strip() if os.path.exists(d+'/outcome.txt') else None,
     'load_s':int(dur[1]) if dur else None,'completed':len(rows),
     'failed':len(open(d+'/client-errors.log').readlines()) if os.path.exists(d+'/client-errors.log') else 0,
     'prompt_tokens_min_max':[min(r['prompt_tokens'] for r in rows),max(r['prompt_tokens'] for r in rows)] if rows else None,
     'completion_tokens':sorted({r['completion_tokens'] for r in rows}),
     'decode_tok_s_per_stream_median':st.median(r['decode_tok_s'] for r in rows) if rows else None,
     'ttft_ms_median':st.median(r['ttft_ms'] for r in rows) if rows else None,
     'generation_tokens':D('generation_tokens_total'),'aggregate_output_tok_s':round(D('generation_tokens_total')/int(dur[1]),2) if dur else None,
     'drafts':D('spec_decode_num_drafts_total'),'draft_tokens':D('spec_decode_num_draft_tokens_total'),'accepted_tokens':D('spec_decode_num_accepted_tokens_total'),
     'acceptance_pct':round(100*D('spec_decode_num_accepted_tokens_total')/max(D('spec_decode_num_draft_tokens_total'),1),1),
     'acceptance_15s_window_min_max_pct':[round(100*min(acc),1),round(100*max(acc),1)] if acc else None,'preemptions':D('num_preemptions_total'),
     'peak_engine_mib':max(eng,default=None),'min_mem_available_gib':round(min(int(r[1]) for r in M)/1048576,2),'min_swap_free_gib':round(min(int(r[2]) for r in M)/1048576,2),
     'mem_samples':len(M),'container':re.findall(r'container state .*',log)}
    json.dump(o,open(d+'/summary.json','w'),indent=1); print(json.dumps(o,indent=1))
