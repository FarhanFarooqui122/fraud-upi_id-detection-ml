"""Shared UPI VPA feature extraction used by training and inference."""

import math
import re
from collections import Counter
from difflib import SequenceMatcher


LEGIT_HANDLES = list(set([
    'oksbi', 'sbi', 'sbipay',
    'okhdfcbank', 'hdfc', 'hdfcbank',
    'okicici', 'icici', 'icicipay',
    'okaxis', 'axl', 'axis',
    'kotak', 'kmbl', 'kotakbank',
    'paytm', 'ptaxis', 'pthdfc', 'ptsbi',
    'ybl', 'ibl',
    'apl', 'yapl',
    'upi', 'npci',
    'pnb', 'boi', 'bob', 'cnrb', 'union',
    'indus', 'idbi', 'federal', 'hsbc', 'citi',
    'scb', 'rbl', 'yes', 'idfc', 'dbs',
    'cub', 'kvb', 'iob', 'centralbank',
    'syndicatebank', 'allahabad', 'andb',
    'corporation', 'vijayabank', 'denabank',
    'orientalbank', 'uco', 'fbl', 'ikwik',
    'pingpay', 'jupiteraxis', 'slice', 'niyoicici',
    'fifederal', 'naviaxis', 'mahb', 'jkb',
    'karnataka', 'tmbl', 'dcb', 'equitas',
    'suryoday', 'utib', 'ratn', 'ibkl',
    'barodampay', 'cmsidfc', 'ptys', 'ptsbi', 'ptaxis', 'pthdfc', 'ptyes',
    'ptkotak', 'ptidfc', 'ptindus', 'ptrbl', 'ptfederal',
]))

LEGIT_HANDLES_SET = set(LEGIT_HANDLES)

FRAUD_HANDLES = list(set([
    'oksb1', 'ok5bi', 'okzbi', 'oksb11', 'okssbi',
    'oksbii', 'oksbie', 'oksb1i', '0ksbi', 'oksbj',
    'okhdfcb4nk', 'okhdfcbnak', 'okhdtcbank', 'okhdfcban',
    'okhdfcbanks', 'okhdfcb4nks', 'okhdfc8ank', 'okhdfcbamk',
    'okicic1', 'okicicl', 'ok1cici', 'okicicii',
    'okiccii', 'okicic11', 'ok1c1c1', 'okicicl1',
    'ax1', 'axil', 'axls', 'ax1s', 'axi1',
    'axiss', 'axxl', 'axll', '4xl', 'axl1',
    'paytmm', 'payytm', 'paytmn', 'p4ytm', 'payt1m',
    'paytml', 'pa7tm', 'paytmm1', 'paytnn', 'p4ytmm',
    'yb1', 'ybl1', 'yb11', 'ybll', 'y8l',
    'yibl', 'ybl2', '7bl', 'yb1l',
    'upi-secure', 'upi-verify', 'upi-kyc',
    'npci-help', 'npci-kyc', 'npci-care',
    'rbi-help', 'rbi-alert', 'rbi-notice',
    'gov-upi', 'gov-pay', 'gov-transfer',
    'fakebank99', 'secure123', 'verify99',
    'safebank1', 'trustpay99', 'bankhelp1',
    'payhelpdesk', 'upifraud1', 'fakepay99',
    'sb1', 'hd4c', '1cici', '4xis', 'p4ytm',
    '0ksbi', 'okaxls', 'ok1cici', 'iib1', 'yb1l',
    'pay123', 'upi456', 'bank789', 'secure000',
    'xyzpay', 'abcupi', 'pay999', 'upi000',
]))

TRUSTED_VPAS = [
    'sbi@oksbi', 'hdfc@okhdfcbank', 'paytm@paytm',
    'npci@upi', 'icici@okicici',
]

SUSPICIOUS_KEYWORDS = list(set([
    'kyc', 'ekyc', 'kycupdate', 'kycverify', 'kycexpired',
    'verify', 'verification', 'verified', 'unverified',
    'validate', 'validation', 'activate', 'activation',
    'secure', 'security', 'secured', 'unsecure',
    'blocked', 'unblock', 'suspend', 'suspended',
    'locked', 'unlock', 'freeze', 'frozen',
    'disabled', 'enable', 'deactivate', 'reactivate',
    'bank', 'banking', 'netbanking', 'mobilebanking',
    'account', 'savings', 'current', 'deposit',
    'withdrawal', 'transfer', 'transaction', 'payment',
    'balance', 'statement', 'passbook', 'cheque',
    'loan', 'emi', 'credit', 'debit',
    'otp', 'pin', 'mpin', 'password', 'passwd',
    'credential', 'login', 'signin', 'signup',
    'auth', 'authenticate', 'token', 'session',
    'help', 'helpdesk', 'helpline', 'helpcenter',
    'support', 'customersupport', 'customercare',
    'service', 'services', 'care', 'assist',
    'tollfree', 'tollfreenumber', 'callcenter',
    'grievance', 'complaint', 'feedback', 'query',
    'contact', 'reach', 'connect', 'chat',
    'official', 'offical', 'govt', 'gov', 'government',
    'india', 'bharat', 'national', 'central', 'state',
    'ministry', 'department', 'authority', 'board',
    'commission', 'corporation', 'council', 'bureau',
    'rbi', 'npci', 'sebi', 'irdai', 'pfrda',
    'uidai', 'gstn', 'incometax', 'cbdt', 'cbic',
    'enforcement', 'cbi', 'ed', 'itr',
    'tax', 'gst', 'tds', 'refund',
    'taxrefund', 'itrrefund', 'taxreturn', 'taxfiling',
    'taxnotice', 'taxpay', 'taxdue', 'taxclear',
    'reward', 'rewards', 'bonus', 'cashback',
    'offer', 'offers', 'deal', 'deals', 'discount',
    'coupon', 'voucher', 'gift', 'giftcard',
    'free', 'freebie', 'freemoney', 'freerecharge',
    'lucky', 'luckydraw', 'winner', 'winning',
    'prize', 'prizewin', 'jackpot', 'lottery',
    'congratulations', 'congrats', 'selected', 'chosen',
    'urgent', 'urgently', 'immediately', 'asap',
    'deadline', 'lastchance', 'expire', 'expiry',
    'warning', 'alert', 'notice', 'notification',
    'actionrequired', 'required', 'mandatory',
    'final', 'lastnotice', 'critical',
    'money', 'cash', 'fund', 'funds', 'finance',
    'wallet', 'paywallet', 'moneywallet', 'ewallet',
    'earn', 'earnings', 'income', 'salary', 'wage',
    'profit', 'investment', 'invest',
    'scheme', 'schemes', 'program', 'programme',
    'yojana', 'pradhanmantri', 'pm', 'pmjay',
    'pmkisan', 'pmawas', 'pmjandhan', 'ujjwala',
    'ayushman', 'mudra', 'startup', 'digital',
    'modi', 'pmo', 'cmo',
    'president', 'minister', 'collector', 'officer',
    'inspector', 'police', 'magistrate', 'judge',
    'crypto', 'bitcoin', 'btc', 'eth', 'usdt',
    'nft', 'mining', 'miner',
    'trade', 'trading', 'forex', 'stock', 'share',
    'loans', 'personalloan', 'homeloan',
    'carloan', 'instant', 'quickloan', 'easyloan',
    'approval', 'approved', 'sanctioned', 'disburse',
    'recharge', 'topup', 'bill', 'billpay',
    'electricity', 'water', 'gas', 'dth',
    'test', 'demo', 'sample', 'dummy', 'fake',
    'temp', 'temporary', 'trial', 'pilot',
    'admin', 'root', 'superuser', 'master',
    'backup', 'recovery', 'restore', 'reset',
]))


def extract_features(vpa):
    """Extract the model's numeric feature vector from a UPI VPA.

    Returns None when the input has no ``@`` separator. The order of keys is
    not relied on; the inference path selects the saved training columns.
    """
    vpa = vpa.lower().strip()

    if '@' not in vpa:
        return None

    local, handle = vpa.split('@', 1)

    features = {}

    features['vpa_length'] = len(vpa)
    features['local_length'] = len(local)
    features['handle_length'] = len(handle)

    features['digit_count'] = sum(c.isdigit() for c in local)
    features['digit_ratio'] = features['digit_count'] / max(len(local), 1)
    features['special_char_count'] = sum(c in '._-' for c in local)
    features['uppercase_count'] = sum(c.isupper() for c in vpa)
    features['has_hyphen_in_local'] = int('-' in local)
    features['has_official_keyword'] = int(
        any(kw in local for kw in ['npci', 'rbi', 'care', 'govt', 'official', 'support'])
    )
    features['is_qr_pattern'] = int(bool(re.match(r'^(paytmqr|gpay|phonepe|bhimupi)[a-z0-9]{6,10}$', local)))

    features['handle_is_known'] = int(handle in LEGIT_HANDLES_SET)
    features['handle_has_digits'] = int(bool(re.search(r'\d', handle)))
    features['handle_has_hyphen'] = int('-' in handle)

    local_parts = re.split(r'[.\-_]', local)
    features['has_suspicious_keyword'] = int(
        any(kw in part for part in local_parts for kw in SUSPICIOUS_KEYWORDS)
    )
    features['suspicious_part_count'] = sum(
        1 for part in local_parts for kw in SUSPICIOUS_KEYWORDS if kw in part
    )

    features['local_is_all_digits'] = int(local.isdigit())
    features['local_very_long'] = int(len(local) > 20)
    features['local_very_short'] = int(len(local) < 3)
    features['consecutive_digits'] = len(max(re.findall(r'\d+', local) or [''], key=len))

    max_sim = 0
    for trusted in TRUSTED_VPAS:
        sim = SequenceMatcher(None, vpa, trusted).ratio()
        max_sim = max(max_sim, sim)
    features['max_trusted_similarity'] = max_sim
    features['is_close_to_trusted'] = int(0.7 < max_sim < 1.0)

    counts = Counter(local)
    entropy = -sum((c / len(local)) * math.log2(c / len(local))
                   for c in counts.values())
    features['local_entropy'] = round(entropy, 4)

    return features
