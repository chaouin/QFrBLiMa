#!/usr/bin/env python3
"""Read-only structural and contrastive audit of the released QFrBLiMa CSV."""
import argparse
import csv
import hashlib
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
FIELDS = 'pair_id feature_id domaine text_FI text_FQ label_FI label_FQ marker_FI marker_FQ source concept_id'.split()
TOKEN = re.compile(r'[^\W_]+|[^\w\s]', re.UNICODE)
GRAMMAR = set("le la les l un une des du de d au aux ce cet cette ces mon ma mes ton ta tes son sa ses notre nos votre vos leur leurs il elle ils elles est sont était étaient a ont nouveau nouvelle nouvel nouveaux nouvelles tout toute tous toutes quel quelle quels quelles".split())

def normalize(text):
    return ' '.join(unicodedata.normalize('NFC', text).casefold().translate(str.maketrans({'’': "'", 'ʼ': "'", '‐': '-', '‑': '-'})).split())

def tokens(text):
    return TOKEN.findall(normalize(text))

def spans(text, variant):
    return [(i, i+len(variant)) for i in range(len(text)-len(variant)+1) if variant and text[i:i+len(variant)] == variant]

def masked(text, span):
    i,j = span
    return text[:i]+['<VARIANT>']+text[j:]

def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1):
            new.append(min(new[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=new
    return row[-1]

# Post-hoc surface-form inventory: not independent annotation.
ALIASES = {
    ('OQLF_011', 'FI'): ('baskets',), ('OQLF_011', 'FQ'): ('espadrilles',),
    ('OQLF_050', 'FI'): ("canoë d'expédition",),
    ('OQLF_052', 'FI'): ('pécans',), ('OQLF_052', 'FQ'): ('pacanes',),
    ('OQLF_106', 'FI'): ('pince-cravate',), ('OQLF_108', 'FI'): ('fixe-cravate',),
    ('OQLF_110', 'FI'): ('gymnaste-animatrice',), ('OQLF_112', 'FI'): ('présidente',),
}
ORTHOGRAPHIC_REUSE = {frozenset(('OQLF_049','OQLF_050')), frozenset(('OQLF_107','OQLF_108'))}
AGREEMENT = {frozenset(x.split('/')) for x in (
    'commencent/commence grand/grande faite/fait lourde/lourd fermé/fermée installé/installée '
    'glissant/glissante resté/restée chaud/chaude bleu/bleue posé/posée prochain/prochaine '
    'vieux/vieille montée/monté indiquée/indiqué annuel/annuelle indépendant/indépendante '
    'demandé/demandée stationné/stationnée excellente/excellent récent/récente cassée/cassé '
    'rangé/rangée appliquée/appliqué abondante/abondant élevée/élevé créée/créé ouvert/ouverte '
    'adaptée/adapté retiré/retirées adapté/adaptées officiel/officielle grillés/grillées').split()}
GRAMMAR.update(('nouveau','nouvelle'))
PREPOSITIONS = {'à','au','aux','chez','dans','sur','en','de','du','des'}

def adjusted_spans(text, marker, feature, side):
    return sorted(set(spans(text,tokens(marker))) | {span for alias in ALIASES.get((feature,side),()) for span in spans(text,tokens(alias))})

def edit_kind(edit):
    a,b=edit['FI'],edit['FQ']
    if not a or not b: return 'other_residual_edits'
    # Equal-length replacements can contain both function words and inflections.
    if len(a)==len(b) and all(x==y or (x in GRAMMAR and y in GRAMMAR) or frozenset((x,y)) in AGREEMENT for x,y in zip(a,b)):
        return 'possible_grammatical_agreement' if any(frozenset((x,y)) in AGREEMENT for x,y in zip(a,b)) else 'possible_function_word_adjustment'
    if set(a+b) <= GRAMMAR | {"'",'à'}:
        if "'" in a+b or set(a+b)&{'au','aux','du'}: return 'possible_elision_contraction'
        return 'possible_function_word_adjustment'
    if set(a+b) <= GRAMMAR | PREPOSITIONS | {"'"} and set(a+b)&PREPOSITIONS:
        return 'possible_syntactic_adjustment'
    return 'other_residual_edits'

def audit_pair(r):
    a,b=tokens(r['text_FI']),tokens(r['text_FQ'])
    ma,mb=tokens(r['marker_FI']),tokens(r['marker_FQ'])
    sa,sb=spans(a,ma),spans(b,mb)
    literal_sa,literal_sb=sa,sb
    sa=adjusted_spans(a,r['marker_FI'],r['feature_id'],'FI')
    sb=adjusted_spans(b,r['marker_FQ'],r['feature_id'],'FQ')
    # Word lengths use orthographic whitespace units, not model subwords.
    wa,wb=[len(re.findall(r'[^\W_]+(?:[\'’-][^\W_]+)*',normalize(r[k]))) for k in ('text_FI','text_FQ')]
    result=dict(pair_id=r['pair_id'],feature_id=r['feature_id'],domaine=r['domaine'],text_FI=r['text_FI'],text_FQ=r['text_FQ'],marker_FI=r['marker_FI'],marker_FQ=r['marker_FQ'],concept_id=r['concept_id'],literal_matches_FI=len(literal_sa),literal_matches_FQ=len(literal_sb),adjusted_matches_FI=len(sa),adjusted_matches_FQ=len(sb),surface_FI=' '.join(a[sa[0][0]:sa[0][1]]) if len(sa)==1 else '',surface_FQ=' '.join(b[sb[0][0]:sb[0][1]]) if len(sb)==1 else '',opposite_variant_in_FI=any(not any(i>=u and j<=v for u,v in sa) for i,j in adjusted_spans(a,r['marker_FQ'],r['feature_id'],'FQ')),opposite_variant_in_FQ=any(not any(i>=u and j<=v for u,v in sb) for i,j in adjusted_spans(b,r['marker_FI'],r['feature_id'],'FI')),words_FI=wa,words_FQ=wb,word_delta=wb-wa,token_edit_distance=distance(a,b),normalized_token_edit_distance=distance(a,b)/max(1,len(a),len(b)),masked_edit_distance='',masked_FI='',masked_FQ='',residual_edits='',residual_types='')
    if len(sa)!=1 or len(sb)!=1:
        result['status']='missing_adjusted_variant' if not sa or not sb else 'ambiguous_variant_span'
        return result
    x,y=masked(a,sa[0]),masked(b,sb[0]); result.update(masked_FI=' '.join(x),masked_FQ=' '.join(y),masked_edit_distance=distance(x,y))
    edits=[]
    for tag,i,j,k,l in SequenceMatcher(None,x,y,autojunk=False).get_opcodes():
        if tag!='equal': edits.append(dict(operation=tag,FI=x[i:j],FQ=y[k:l]))
    result['residual_edits']=json.dumps(edits,ensure_ascii=False)
    changed=[t for e in edits for t in e['FI']+e['FQ']]
    # This is only a heuristic flag; it is not grammatical analysis.
    kinds=[edit_kind(e) for e in edits]
    # Explicit post-hoc review flags; do not mask additional words or assert equivalence.
    for i,e in enumerate(edits):
        if r['feature_id']=='OQLF_042' and e['FI']==[] and e['FQ']==['des','comptes']:
            kinds[i]='possible_marker_boundary_difference'
        if r['feature_id']=='OQLF_182' and e['FI']==['de'] and e['FQ']==[]:
            kinds[i]='possible_syntactic_adjustment'
    result['residual_types']=json.dumps(kinds)
    priority=('other_residual_edits','possible_marker_boundary_difference','possible_syntactic_adjustment','possible_grammatical_agreement','possible_elision_contraction','possible_function_word_adjustment')
    result['status']=next((k for k in priority if k in kinds),'variant_only')
    return result

def write_csv(path,rows,fields):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

# Author decisions are separate from automatic classifications.
REVIEW_FIELDS = ('pair_id', 'benchmark_sha256', 'audit_sha256', 'automatic_status',
                 'manual_review_status', 'reviewer_role', 'manual_review_reason')
FINGERPRINT_FIELDS = ('pair_id', 'feature_id', 'concept_id', 'text_FI', 'text_FQ',
                      'marker_FI', 'marker_FQ', 'status', 'residual_edits', 'residual_types',
                      'adjusted_matches_FI', 'adjusted_matches_FQ', 'opposite_variant_in_FI',
                      'opposite_variant_in_FQ', 'masked_FI', 'masked_FQ')


def audit_fingerprint(row):
    payload = {key: str(row[key]) for key in FINGERPRINT_FIELDS}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()


def integrate_manual_review(audits, reviews, path, digest):
    required = {r['pair_id']: r for r in reviews}
    decisions = {}
    if path.is_file():
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if not set(REVIEW_FIELDS) <= set(reader.fieldnames or []):
                raise ValueError('Invalid manual review CSV columns')
            for decision in reader:
                pid = decision['pair_id']
                if pid in decisions or pid not in required:
                    raise ValueError(f'Duplicate or unexpected manual decision: {pid}')
                row = required[pid]
                if (decision['benchmark_sha256'] != digest or
                        decision['audit_sha256'] != audit_fingerprint(row) or
                        decision['automatic_status'] != row['status']):
                    raise ValueError(f'Stale or mismatched manual decision: {pid}')
                if (decision['manual_review_status'] not in ('accepted', 'rejected', 'pending') or
                        decision['reviewer_role'] != 'benchmark_author' or
                        (decision['manual_review_status'] != 'pending' and not decision['manual_review_reason'].strip())):
                    raise ValueError(f'Invalid manual decision: {pid}')
                decisions[pid] = decision
    for row in audits:
        pid = row['pair_id']
        needed = pid in required
        decision = decisions.get(pid, {})
        state = decision.get('manual_review_status', 'pending' if needed else 'not_required')
        row.update(automatic_status=row['status'], manual_review_required=needed,
                   manual_review_status=state, reviewer_role=decision.get('reviewer_role', ''),
                   manual_review_reason=decision.get('manual_review_reason', ''),
                   final_audit_status='automatically_accepted' if not needed else
                   {'accepted':'manually_accepted', 'rejected':'rejected', 'pending':'pending'}[state])
    counts = Counter(r['final_audit_status'] for r in audits)
    accepted = counts['automatically_accepted'] + counts['manually_accepted']
    return dict(n_pairs=len(audits), automatically_accepted=counts['automatically_accepted'],
                manual_review_required=len(reviews), manual_review_accepted=counts['manually_accepted'],
                manual_review_rejected=counts['rejected'], manual_review_pending=counts['pending'],
                total_accepted=accepted, acceptance_rate=accepted/len(audits) if audits else None,
                unresolved_anomalies=counts['rejected']+counts['pending'],
                reviewer_role='benchmark_author', independent_human_validation=False,
                manual_review_sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results/validation/structure')
    p.add_argument('--expected-sha256',required=True)
    p.add_argument('--manual-review', type=Path, default=ROOT/'data/validation/manual_review.csv')
    args=p.parse_args(); benchmark=ROOT/'data/qfrblima.csv'
    digest=hashlib.sha256(benchmark.read_bytes()).hexdigest()
    if digest!=args.expected_sha256.lower(): p.error('Benchmark SHA-256 mismatch; no audit performed')
    if args.out.resolve()==benchmark.parent.resolve(): p.error('Use a separate results directory')
    with benchmark.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f); missing=set(FIELDS)-set(reader.fieldnames or [])
        if missing: p.error(f'Missing columns: {sorted(missing)}')
        rows=list(reader)
    if any(None in r or any(r[k] is None for k in FIELDS) for r in rows): p.error('Malformed CSV row')
    issues=[]
    def issue(code,identifier,detail): issues.append(dict(code=code,identifier=identifier,detail=detail))
    groups=defaultdict(list)
    for r in rows: groups[r['feature_id']].append(r)
    if len(rows)!=1205: issue('pair_count','dataset',str(len(rows)))
    if len(groups)!=241: issue('marker_count','dataset',str(len(groups)))
    for pid,n in Counter(r['pair_id'] for r in rows).items():
        if n!=1: issue('duplicate_pair_id',pid,str(n))
    for fid,g in groups.items():
        if len(g)!=5: issue('context_count',fid,str(len(g)))
        for col in ('marker_FI','marker_FQ','domaine','source','concept_id'):
            if len({normalize(r[col]) for r in g})!=1: issue('inconsistent_marker_metadata',fid,col)
    pair_groups=defaultdict(list); sentence_groups=defaultdict(list)
    for r in rows:
        pid=r['pair_id']
        for k in FIELDS:
            if not r[k].strip(): issue('empty_field',pid,k)
        if (r['label_FI'],r['label_FQ'])!=('0','1'): issue('invalid_labels',pid,'expected FI=0, FQ=1')
        if normalize(r['text_FI'])==normalize(r['text_FQ']): issue('identical_candidates',pid,'normalized equality')
        if normalize(r['marker_FI'])==normalize(r['marker_FQ']): issue('identical_variants',pid,'normalized equality')
        if not re.fullmatch(re.escape(r['feature_id'])+r'_P\d+',pid): issue('pair_id_format',pid,r['feature_id'])
        u=urlparse(r['source']);
        if u.scheme not in ('http','https') or not u.netloc: issue('invalid_source_url',pid,r['source'])
        pair_groups[tuple(sorted((normalize(r['text_FI']),normalize(r['text_FQ']))))].append(pid)
        for k in ('FI','FQ'): sentence_groups[normalize(r['text_'+k])].append(pid+':'+k)
    duplicates=[]
    for kind,groups_ in [('pair',pair_groups),('sentence',sentence_groups)]:
        for key,ids in groups_.items():
            if len(ids)>1: duplicates.append(dict(kind=kind,occurrences=len(ids),identifiers=';'.join(ids),normalized_text=json.dumps(key,ensure_ascii=False)))
    lookup_rows={r['pair_id']:r for r in rows}
    for d in duplicates:
        ids=d['identifiers'].split(';')
        rr=[lookup_rows[i.split(':')[0]] for i in ids]
        features={r['feature_id'] for r in rr}; concepts={r['concept_id'] for r in rr}
        d.update(feature_ids=';'.join(sorted(features)),concept_ids=';'.join(sorted(concepts)),cross_label=d['kind']=='sentence' and len({i.rsplit(':',1)[1] for i in ids})>1, reuse_type=('intentional_orthographic_reuse' if frozenset(features) in ORTHOGRAPHIC_REUSE and len(ids)==2 else 'unclassified_pair_reuse') if d['kind']=='pair' else ('within_concept_shared_sentence' if len(concepts)==1 else 'cross_concept_shared_sentence'))
    # Validate the released thematic mapping and actual candidate-order manifests.
    mapping_path=ROOT/'data/domain_to_broad_category.csv'
    manifest_dir=ROOT/'data/manifests'
    order_counts={}; auxiliary_hashes={}
    if mapping_path.is_file():
        auxiliary_hashes['domain_mapping']=hashlib.sha256(mapping_path.read_bytes()).hexdigest()
        with mapping_path.open(encoding='utf-8-sig',newline='') as f: mapping=list(csv.DictReader(f))
        primary=lambda r: re.split(r'[>;]',r['domaine'],maxsplit=1)[0].strip()
        domains=Counter(primary(r) for r in rows)
        if len({r['broad_category'] for r in mapping})!=12: issue('category_count','mapping','expected 12')
        if Counter(r['primary_domain'] for r in mapping)!=Counter({k:1 for k in domains}): issue('domain_coverage','mapping','domains missing, repeated or extra')
        for m in mapping:
            d=m['primary_domain']; n=len({r['feature_id'] for r in rows if primary(r)==d})
            if m['n_pairs']!=str(domains[d]) or m['n_markers']!=str(n): issue('domain_count',d,'mapping differs from benchmark')
    else: issue('missing_mapping','mapping',str(mapping_path))
    lookup={r['pair_id']:r for r in rows}; orders={}
    for order in ('original','inverted'):
        path=manifest_dir/f'{order}.csv'
        if not path.is_file():
            issue('missing_manifest',order,str(path)); continue
        auxiliary_hashes[order]=hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding='utf-8-sig',newline='') as f: jobs=list(csv.DictReader(f))
        orders[order]={j['pair_id']:j for j in jobs}
        order_counts[order]=dict(Counter(j['true_fq_position'] for j in jobs))
        if Counter(j['pair_id'] for j in jobs)!=Counter({k:1 for k in lookup}): issue('manifest_pair_coverage',order,'pair IDs differ')
        if len({j['judgment_id'] for j in jobs})!=len(jobs): issue('duplicate_judgment_id',order,'not unique')
        for j in jobs:
            r=lookup.get(j['pair_id']); pos=j['true_fq_position']
            if r is None: continue
            expected=(r['text_FQ'],r['text_FI']) if pos=='A' else (r['text_FI'],r['text_FQ'])
            if pos not in ('A','B') or (j['candidate_a'],j['candidate_b'])!=expected or j['feature_id']!=r['feature_id']: issue('manifest_candidate_mismatch',j['pair_id'],order)
        if abs(order_counts[order].get('A',0)-order_counts[order].get('B',0))>1: issue('position_imbalance',order,str(order_counts[order]))
    if len(orders)==2:
        for pid in orders['original'].keys() & orders['inverted'].keys():
            a,b=orders['original'][pid],orders['inverted'][pid]
            if (a['candidate_a'],a['candidate_b'])!=(b['candidate_b'],b['candidate_a']) or a['true_fq_position']==b['true_fq_position'] or b['original_judgment_id']!=a['judgment_id']: issue('inversion_mismatch',pid,'inverted manifest')
    audits=[audit_pair(r) for r in rows]
    reviews=[r for r in audits if r['status']!='variant_only' or r['opposite_variant_in_FI'] or r['opposite_variant_in_FQ']]
    # Exact repeated masked contexts and near duplicates within each marker only.
    near=[]; by_marker=defaultdict(list)
    for r in audits:
        if r['masked_FI']: by_marker[r['feature_id']].append(r)
    for fid,g in by_marker.items():
        for i,a in enumerate(g):
            for b in g[i+1:]:
                sim=min(SequenceMatcher(None,a[k].split(),b[k].split(),autojunk=False).ratio() for k in ('masked_FI','masked_FQ'))
                if sim>=0.9: near.append(dict(feature_id=fid,pair_id_a=a['pair_id'],pair_id_b=b['pair_id'],similarity=sim))
    priority_reviews=[r for r in reviews if r['status'] in ('other_residual_edits','possible_marker_boundary_difference','possible_syntactic_adjustment','missing_adjusted_variant','ambiguous_variant_span') or r['opposite_variant_in_FI'] or r['opposite_variant_in_FQ']]
    try:
        final_review = integrate_manual_review(audits, reviews, args.manual_review, digest)
    except ValueError as exc:
        p.error(str(exc))
    final_review['audit_completed'] = bool(audits) and not issues and final_review['unresolved_anomalies']==0
    args.out.mkdir(parents=True,exist_ok=True)
    fields=list(audits[0]) if audits else ['pair_id']
    write_csv(args.out/'pair_audit.csv',audits,fields)
    write_csv(args.out/'structural_issues.csv',issues,['code','identifier','detail'])
    write_csv(args.out/'review_queue.csv',reviews,fields)
    write_csv(args.out/'priority_review_queue.csv',priority_reviews,fields)
    write_csv(args.out/'pending_review_queue.csv',[r for r in reviews if r['manual_review_status']=='pending'],fields)
    write_csv(args.out/'duplicates.csv',duplicates,['kind','occurrences','identifiers','normalized_text','feature_ids','concept_ids','cross_label','reuse_type'])
    write_csv(args.out/'near_duplicate_contexts.csv',near,['feature_id','pair_id_a','pair_id_b','similarity'])
    STATUS_FIELDS=('variant_only','possible_function_word_adjustment','possible_elision_contraction','possible_grammatical_agreement','possible_syntactic_adjustment','possible_marker_boundary_difference','other_residual_edits','missing_adjusted_variant','ambiguous_variant_span')
    marker_rows=[]
    for fid,g in sorted(defaultdict(list, {f:[r for r in audits if r['feature_id']==f] for f in set(r['feature_id'] for r in audits)}).items()):
        counts=Counter(r['status'] for r in g)
        marker_rows.append(dict(feature_id=fid,n_pairs=len(g),**{k:counts[k] for k in STATUS_FIELDS}))
    write_csv(args.out/'marker_summary.csv',marker_rows,['feature_id','n_pairs',*STATUS_FIELDS])
    delta=[r['word_delta'] for r in audits]; status=Counter(r['status'] for r in audits)
    summary=dict(benchmark_sha256=digest,n_pairs=len(rows),n_markers=len(set(r['feature_id'] for r in rows)),structural_issue_count=len(issues),structural_issue_types=dict(Counter(r['code'] for r in issues)),contrastive_status=dict(status),both_variants_unique=sum(r['literal_matches_FI']==r['literal_matches_FQ']==1 for r in audits),both_variants_present=sum(r['literal_matches_FI']>0 and r['literal_matches_FQ']>0 for r in audits),review_count=len(reviews),duplicate_pair_groups=sum(r['kind']=='pair' for r in duplicates),duplicate_sentence_groups=sum(r['kind']=='sentence' for r in duplicates),near_duplicate_context_pairs=len(near),mean_words_FI=statistics.mean(r['words_FI'] for r in audits) if audits else None,mean_words_FQ=statistics.mean(r['words_FQ'] for r in audits) if audits else None,mean_word_delta=statistics.mean(delta) if delta else None,length_direction=dict(Counter('QFr_longer' if d>0 else 'MFr_longer' if d<0 else 'equal' for d in delta)),mean_normalized_token_edit_distance=statistics.mean(r['normalized_token_edit_distance'] for r in audits) if audits else None,candidate_order_counts=order_counts,auxiliary_sha256=auxiliary_hashes,notes=['Literal normalized matching does not resolve inflections or sense.','Function-word adjustment is a heuristic, not a grammatical verdict.','Near duplicate threshold 0.90; only within-marker comparisons with unique spans.','Candidate order is audited using released manifests, not FI/FQ column order.','No examples removed or modified.'])
    summary.update(priority_review_count=len(priority_reviews), n_concepts=len({r['concept_id'] for r in rows}), both_adjusted_variants_present=sum(r['adjusted_matches_FI']>0 and r['adjusted_matches_FQ']>0 for r in audits), both_adjusted_variants_unique=sum(r['adjusted_matches_FI']==r['adjusted_matches_FQ']==1 for r in audits), reuse_types=dict(Counter(d['reuse_type'] for d in duplicates)), cross_label_sentence_groups=sum(d['cross_label'] for d in duplicates), unique_normalized_pairs=len(pair_groups), unique_normalized_sentences=len(sentence_groups), alias_inventory={f'{k[0]}:{k[1]}':v for k,v in ALIASES.items()})
    summary['notes'] += ['Alias and agreement inventories were derived after inspecting the initial audit; they are not independent validation.', 'Intentional reuse retains all entries; shared text remains statistically dependent.', 'Syntactic and grammatical categories are heuristic flags, not verified judgments.']
    summary['final_contrastive_audit'] = final_review
    summary['notes'].append('Manual acceptance records the benchmark author’s confirmation of residual edits, not independent annotation or semantic validation.')
    (args.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return int(not final_review['audit_completed'])

if __name__=='__main__': raise SystemExit(main())
