import csv, os, sys
csv.field_size_limit(1024*1024)

cat_map = {}
with open('/tmp/gang_labels.csv') as f:
    reader = csv.reader(f)
    next(reader)
    for row in reader:
        cat_map[row[0].strip()] = row[1].strip()

merge = {
    'Phishing Scam': 'Phishing & Impersonation (Websites/Apps/Support)',
    'Impersonation Scam': 'Phishing & Impersonation (Websites/Apps/Support)',
    'Phishing - Status': 'Phishing & Impersonation (Websites/Apps/Support)',
    'Rug Pull Scam': 'Rug Pull/Exit Scam (Tokens/NFTs)',
    'Donation Impersonation Scam': 'Giveaway/Donation/Trust-Trading Scams',
    'Contract Exploit Scam': 'Protocol/Smart Contract/Bridge Exploit & Economic Attack',
    'SIM Swap Scam': 'Account Takeover (SIM Swap/2FA Interception)',
    'Fake Returns Scam': 'Fraudulent Services & Investment Platforms (Ponzi/Cloud Mining/Pig-Butchering)',
    'Other: Investment Scam': 'Other',
}
def normalize(label):
    return merge.get(label, label)

GANG_DIR = '/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/PhishingCrawler/FrameworkAdjusted/components_csv_withAux_0308/'
os.chdir(GANG_DIR)

phish_stats = {'total': 0, 'has_create': 0, 'has_central': 0, 'matched': 0}
spam_stats = {'total': 0, 'out5': 0, 'out10': 0, 'zeros5': 0, 'both': 0}
wallet_stats = {'total': 0, 'central': 0, 'forwarders': 0, 'matched': 0}
hack_stats = {'total': 0, 'high': 0, 'central': 0, 'matched': 0}

files = [f for f in os.listdir('.') if f.endswith('.csv')]
for i, fname in enumerate(files):
    raw = cat_map.get(fname, '')
    if not raw: continue
    label = normalize(raw)
    
    if 'Phishing' in label and 'Protocol' not in label and 'Sanctioned' not in label:
        ttype = 'phish'
    elif label == 'Spamming':
        ttype = 'spam'
    elif 'Wallet Drainer' in label:
        ttype = 'wallet'
    elif 'Protocol' in label and 'Exploit' in label:
        ttype = 'hack'
    else:
        continue
    
    try:
        with open(fname) as f:
            reader = csv.DictReader(f)
            ou = {}; iu = {}
            creates = 0; zeros = 0; high = 0
            osum = {}; isum = {}; nodes = set()
            for j, row in enumerate(reader):
                if j >= 200: break
                s = row.get('source','').strip()
                t = row.get('target','').strip()
                amt_str = row.get('amount','0').strip()
                try: amt = float(amt_str) if amt_str else 0
                except: amt = 0
                tt = row.get('trace_type','')
                nodes.add(s)
                if t:
                    nodes.add(t)
                    ou.setdefault(s, set()).add(t)
                    iu.setdefault(t, set()).add(s)
                    osum[s] = osum.get(s, 0) + amt
                    isum[t] = isum.get(t, 0) + amt
                if amt == 0: zeros += 1
                if amt > 1.0: high += 1
                if tt == 'create': creates += 1
        
        if ttype == 'phish':
            phish_stats['total'] += 1
            if creates >= 1: phish_stats['has_create'] += 1
            central = sum(1 for n in iu if len(iu[n]) >= 3 and len(ou.get(n, set())) >= 1)
            if central >= 1: phish_stats['has_central'] += 1
            if creates >= 1 and central >= 1:
                phish_stats['matched'] += 1
        
        elif ttype == 'spam':
            spam_stats['total'] += 1
            h5 = sum(1 for n in ou if len(ou[n]) >= 5)
            if h5 >= 1: spam_stats['out5'] += 1
            h10 = sum(1 for n in ou if len(ou[n]) >= 10)
            if h10 >= 1: spam_stats['out10'] += 1
            if zeros >= 5: spam_stats['zeros5'] += 1
            if h5 >= 1 and zeros >= 5: spam_stats['both'] += 1
        
        elif ttype == 'wallet':
            wallet_stats['total'] += 1
            central = sum(1 for n in iu if len(iu[n]) >= 3 and len(ou.get(n, set())) >= 1)
            fwds = 0
            for n in nodes:
                if n in isum and n in osum and isum[n] > 0 and osum[n] > 0:
                    ratio = min(isum[n], osum[n]) / max(isum[n], osum[n])
                    if ratio >= 0.8 and len(iu.get(n, set())) >= 2 and len(ou.get(n, set())) >= 1:
                        fwds += 1
            if central >= 1: wallet_stats['central'] += 1
            if fwds >= 2: wallet_stats['forwarders'] += 1
            if central >= 1 or fwds >= 2: wallet_stats['matched'] += 1
        
        elif ttype == 'hack':
            hack_stats['total'] += 1
            central = sum(1 for n in iu if len(iu[n]) >= 2 and len(ou.get(n, set())) >= 1)
            if high >= 2: hack_stats['high'] += 1
            if central >= 1: hack_stats['central'] += 1
            if high >= 2 and central >= 1: hack_stats['matched'] += 1
    except:
        pass
    
    if (i+1) % 5000 == 0:
        print('  {}/{}'.format(i+1, len(files)), file=sys.stderr)

t = phish_stats
print('PHISHING: total={}, create={}({:.1f}%), central={}({:.1f}%), matched={}({:.1f}%)'.format(
    t['total'], t['has_create'], t['has_create']/t['total']*100,
    t['has_central'], t['has_central']/t['total']*100,
    t['matched'], t['matched']/t['total']*100))

t = spam_stats
print('SPAMMING: total={}, out5={}({:.1f}%), out10={}({:.1f}%), zeros5={}({:.1f}%), both={}({:.1f}%)'.format(
    t['total'], t['out5'], t['out5']/t['total']*100,
    t['out10'], t['out10']/t['total']*100,
    t['zeros5'], t['zeros5']/t['total']*100,
    t['both'], t['both']/t['total']*100))

t = wallet_stats
print('WALLET: total={}, central={}({:.1f}%), forwarders={}({:.1f}%), matched={}({:.1f}%)'.format(
    t['total'], t['central'], t['central']/t['total']*100,
    t['forwarders'], t['forwarders']/t['total']*100,
    t['matched'], t['matched']/t['total']*100))

t = hack_stats
print('HACKING: total={}, high={}({:.1f}%), central={}({:.1f}%), matched={}({:.1f}%)'.format(
    t['total'], t['high'], t['high']/t['total']*100,
    t['central'], t['central']/t['total']*100,
    t['matched'], t['matched']/t['total']*100))
