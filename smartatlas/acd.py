"""Anatomy-Constrained Decoding（ACD）：几何关系约束的 LogitsProcessor。

在生成 JSON 的 `adjacent_to` 字符串元素与 `name` 值时，逐 token 掩码掉
不能形成"几何验证过的结构对/清单内结构名"的续写，使清单外声称在解码时
不存在（硬保证，而非事后标记）。

设计：
- 共享全词表字符前缀树（构建一次）：任意字符串前缀 → 合法的下一 token 集。
- 流式 JSON 状态机（增量 O(1)/step）：跟踪 name 值、adjacent_to 数组元素。
- 字符串必须以"完整合法结构名 + 引号"结束；其余字段（spatial_note 等）不约束。

ACD-v2（DirectionConstraintProcessor，见文件尾部）：把硬约束推广到 spatial_note
自由文本里的方向关系——方向词完成时按病例级方向事实表（质心 ±5mm 死区，
tools/build_direction_facts.py 生成）掩码清单外方向，方向词先行时对称地掩码
清单外宾语结构名。
"""

from __future__ import annotations

import torch
from transformers import LogitsProcessor


class VocabTrie:
    """全词表 token 文本的字符前缀树。"""

    def __init__(self, tokenizer):
        self.root = {}
        for tid in range(tokenizer.vocab_size):
            text = tokenizer.decode([tid], skip_special_tokens=False)
            if not text:
                continue
            node = self.root
            for ch in text:
                node = node.setdefault(ch, {})
            node["ids"] = node.get("ids", set()) | {tid}

    def next_tokens(self, prefix: str) -> set[int]:
        """返回所有"文本是 prefix 的非空前缀"的 token（路径上各节点的 id）。"""
        node = self.root
        out: set[int] = set()
        for ch in prefix:
            out |= node.get("ids", set())
            if ch not in node:
                return out
            node = node[ch]
        out |= node.get("ids", set())
        return out


class AnatomyConstraintProcessor(LogitsProcessor):
    def __init__(self, tokenizer, prompt_length: int,
                 structures: list[str], touching_pairs: list[list[str]],
                 vocab_trie: VocabTrie | None = None,
                 pair_constraint: bool = True):
        self.tok = tokenizer
        self.prompt_length = prompt_length
        self.structures = sorted(set(structures))
        # pair_constraint=False 即"仅名称白名单"消融臂：name 字段仍限清单内，
        # 但 adjacent_to 目标允许任意清单内结构（不要求构成事实对）。
        self.pair_constraint = pair_constraint
        partners: dict[str, set[str]] = {s: set() for s in self.structures}
        for a, b in touching_pairs:
            if a in partners and b in partners:
                partners[a].add(b)
                partners[b].add(a)
        self.partners = partners
        self.trie = vocab_trie or VocabTrie(tokenizer)
        self._quote_ids = self._collect_quote_ids()
        self._allowed_memo: dict[tuple[str, tuple[str, ...]], set[int]] = {}
        self._reset()

    def _collect_quote_ids(self) -> set[int]:
        ids = set()
        for tid in range(self.tok.vocab_size):
            text = self.tok.decode([tid], skip_special_tokens=False)
            if text.startswith('"'):
                ids.add(tid)
        return ids

    def _reset(self):
        self._n = 0
        self.in_string = False
        self.current_string = ""
        self.last_closed = ""
        self.expect_value_for = None
        self.array_key = None
        self.last_name_value = ""
        self.mode = "other"

    def _feed(self, text: str):
        for ch in text:
            if self.in_string:
                if ch == '"':
                    self.in_string = False
                    if self.mode == "name_value":
                        self.last_name_value = self.current_string
                        self.expect_value_for = None
                    self.last_closed = self.current_string
                    self.current_string = ""
                    self.mode = "other"
                else:
                    self.current_string += ch
            else:
                if ch == '"':
                    self.in_string = True
                    self.current_string = ""
                    if self.array_key == "adjacent_to":
                        self.mode = "adj_value"
                    elif self.expect_value_for == "name":
                        self.mode = "name_value"
                    else:
                        self.mode = "other"
                elif ch == ":":
                    self.expect_value_for = self.last_closed
                    self.last_key = self.last_closed
                elif ch == "[" and not self.in_string:
                    if self.last_closed == "adjacent_to":
                        self.array_key = "adjacent_to"
                elif ch == "]" and not self.in_string:
                    self.array_key = None

    def _allowed_for_value(self, prefix: str,
                           candidate_names: list[str]) -> set[int]:
        key = (prefix, tuple(candidate_names))
        cached = self._allowed_memo.get(key)
        if cached is not None:
            return cached
        allowed: set[int] = set()
        for name in candidate_names:
            if not name.startswith(prefix):
                continue
            suffix = name[len(prefix):]
            if suffix == "":
                # 名称已完整：只允许引号关闭字符串
                allowed |= self._quote_ids
                continue
            # 允许所有能续写 suffix 的 token（文本是 suffix 的前缀）
            allowed |= self.trie.next_tokens(suffix)
            # 名称完整后紧跟引号的 token（文本以 suffix 开头且随后是引号）
            allowed |= self._tokens_starting_with(suffix + '"')
        self._allowed_memo[key] = allowed
        return allowed

    def _tokens_starting_with(self, text: str) -> set[int]:
        """返回文本以 text 开头的 token（含更长文本）。"""
        node = self.trie.root
        for ch in text:
            if ch not in node:
                return set()
            node = node[ch]
        out: set[int] = set()

        def collect(nd):
            out.update(nd.get("ids", set()))
            for ch2, child in nd.items():
                if ch2 != "ids":
                    collect(child)

        collect(node)
        return out

    def __call__(self, input_ids: torch.LongTensor,
                 scores: torch.FloatTensor) -> torch.FloatTensor:
        seq = input_ids[0]
        # 真实自回归解码中序列只增不减：只处理新增 token，O(1)/step。
        # prompt_length 必须准确（生成起点），不能混入占位 token。
        new_tokens = seq[self.prompt_length + self._n:]
        if len(new_tokens) == 0:
            return scores
        for tid_tensor in new_tokens:
            tid = int(tid_tensor.item())
            self._feed(self.tok.decode([tid], skip_special_tokens=False))
            self._n += 1
        if not self.in_string or self.mode == "other":
            return scores
        if self.mode == "name_value":
            allowed = self._allowed_for_value(self.current_string, self.structures)
        elif self.mode == "adj_value":
            if not self.pair_constraint:
                # 消融臂：目标只要是清单内结构即可
                allowed = self._allowed_for_value(self.current_string,
                                                  self.structures)
                if not allowed:
                    allowed = self._quote_ids
                return self._mask(scores, allowed)
            partners = sorted(self.partners.get(self.last_name_value, set()))
            if not partners:
                # 当前结构不在任何事实对中 → 禁止一切非引号字符，迫使其关闭数组
                return self._mask(scores, self._quote_ids)
            allowed = self._allowed_for_value(self.current_string, partners)
        else:
            return scores
        if not allowed:
            # 前缀已不合法（理论上被掩码约束不会发生）：兜底允许引号，避免死锁
            allowed = self._quote_ids
        return self._mask(scores, allowed)

    @staticmethod
    def _mask(scores: torch.FloatTensor, allowed: set[int]) -> torch.FloatTensor:
        if not allowed:
            return scores
        mask = torch.full_like(scores, float("-inf"))
        idx = torch.tensor(sorted(allowed), dtype=torch.long,
                           device=scores.device)
        # 一次性向量化写入，避免逐 token 的 GPU 同步
        mask.index_fill_(1, idx, 0.0)
        return scores + mask


# ---------------------------------------------------------------------------
# ACD-v2：自由文本方向约束（C-FT-1 审计发现 spatial_note 方向声称 ~17% 错误，
# ACD 管不到；此处把硬约束推广到该字段内的方向关系）。
#
# 实现要点：匹配全程在 UTF-8 **字节级**进行。Mistral 等 tokenizer 对罕用汉字
# 走 byte-fallback（"脊" = <0xE8><0x84><0x8A> 三个单字节 token），字符级
# decode([tid]) 拿不到完整汉字；字节流对 Qwen（中文合并 token）与 Mistral
# （字节 token）统一成立。UTF-8 自同步（多字节字符的字节均 ≥0x80，ASCII 标点
# 不会出现在多字节序列内），故后缀匹配天然字符对齐。
# ---------------------------------------------------------------------------

import re as _re

# 约束方向词表：全部为多字词（防与"左肺/下腔静脉"等结构名的单字冲突）。
# 事实表只登记 6 个基本方向词；头侧/足侧/之上/之下/内侧/外侧及
# 前侧/后侧/上侧/下侧（冒烟实测发现的模型绕行变体）无事实表映射，
# 完成时一律被掩码——方向声称被强制收敛到 6 词受控词表。
DIRECTION_WORDS = ["上方", "下方", "前方", "后方", "头侧", "足侧",
                   "左侧", "右侧", "内侧", "外侧", "之上", "之下",
                   "前侧", "后侧", "上侧", "下侧",
                   # ACD-v2.1：Mistral 臂实测绕行变体（恒禁，强制收敛到 6 词）
                   "前面", "后面", "上面", "下面", "左方", "右方",
                   "左边", "右边"]
# (词字节, 词) 对
_DIR_PAIRS = [(w.encode("utf-8"), w) for w in DIRECTION_WORDS]
# 子句边界（ASCII + 中文标点）：命中即重置"最近宾语/方向词"跟踪
_CLAUSE_SEPS_B = [s.encode("utf-8") for s in "。，；！？!?,;\n"]
_BYTE_TOKEN_PAT = _re.compile(r"<0x([0-9A-Fa-f]{2})>")

# 每个 tokenizer 一次的词表扫描产物：token 字节、词包含索引、字节前缀树
_TOK_CACHE: dict[int, tuple[list[bytes], dict[bytes, set[int]], dict]] = {}


class _ByteTrie:
    """token 字节串的前缀树（与 VocabTrie 同语义，键为字节）。"""

    def __init__(self):
        self.root: dict = {}

    def add(self, data: bytes, tid: int):
        node = self.root
        for b in data:
            node = node.setdefault(b, {})
        node["ids"] = node.get("ids", set()) | {tid}

    def tokens_starting_with(self, prefix: bytes) -> set[int]:
        """字节串以 prefix 开头的所有 token id。"""
        node = self.root
        for b in prefix:
            if b not in node:
                return set()
            node = node[b]
        out: set[int] = set()

        def collect(nd):
            out.update(nd.get("ids", set()))
            for k, child in nd.items():
                if k != "ids":
                    collect(child)

        collect(node)
        return out


def _token_bytes(tokenizer, tid: int) -> bytes:
    """token 的精确字节表示：byte-fallback token（<0xXX>）取该字节；
    其余取 decode 文本的 UTF-8 编码。"""
    piece = tokenizer.convert_ids_to_tokens(tid)
    m = _BYTE_TOKEN_PAT.fullmatch(piece or "")
    if m:
        return bytes([int(m.group(1), 16)])
    text = tokenizer.decode([tid], skip_special_tokens=False)
    return text.encode("utf-8")


def _shared_tok_index(tokenizer, words_b: list[bytes]):
    key = id(tokenizer)
    if key not in _TOK_CACHE:
        tok_bytes: list[bytes] = []
        contains: dict[bytes, set[int]] = {w: set() for w in words_b}
        trie = _ByteTrie()
        for tid in range(tokenizer.vocab_size):
            tb = _token_bytes(tokenizer, tid)
            tok_bytes.append(tb)
            if tb:
                trie.add(tb, tid)
                for w in words_b:
                    if w in tb:
                        contains[w].add(tid)
        _TOK_CACHE[key] = (tok_bytes, contains, trie.root)
    return _TOK_CACHE[key]


# 单字器官同义词白名单：默认要求同义词 ≥2 字（防"左/右/上/下"等方向语素与
# "左肺"类结构名冲突）；但 OOD 输出实测大量使用单字器官名（胃/肝/脾/胰/喉），
# 这些字在本任务语料中无歧义（不构成方向词、不作其他结构的偏旁语素），
# 不收进来会导致宾语识别失败、方向约束退化为存在性口径（ACD-v2.1 AP 臂残余
# 错误的最大来源，见登记表 C-ACD-9c 备注）。肾/肠 因左右/结直肠歧义不收。
_SAFE_SINGLE_CHAR_SYN = frozenset("胃肝脾胰喉")


class DirectionConstraintProcessor(LogitsProcessor):
    """spatial_note 自由文本的方向关系硬约束（字节级实现，见模块注释）。

    - 仅在 spatial_note 值字符串内激活；该字符串的主语 S = 当前结构对象的
      name 值（流式 JSON 状态机跟踪 last_name_value）。
    - 方向词约束：一个方向词即将完成时，若子句内已有宾语 O，允许集 =
      facts(S,O)；否则允许集 = {d : ∃O, d ∈ facts(S,O)}（存在性）。不允许的
      方向词的完成 token 被掩码（单 token 内含全词、跨 token 字节前缀两种
      完成方式都处理）。S 无任何方向事实时所有方向词不可生成。
    - 宾语约束：子句内刚完成方向词 d 且尚无宾语时，完成一个结构名（同义词
      表字节级最长匹配）仅当其 canonical ∈ {O : d ∈ facts(S,O)} 才允许；
      主语自身的提及不算宾语、不受限。
    - 死区/无事实的 方向-宾语 组合：该方向词对该宾语不可生成（约束点）。
    - 其余一切文本不受影响（只掩码"会完成违禁词"的候选 token）。

    direction_facts: {"S|O": ["前方", ...]}（病例级，build_direction_facts.py
    输出中该病例的子字典）。synonyms: canonical -> 同义词列表
    （audit_freetext_direction.build_synonym_table()）。
    """

    def __init__(self, tokenizer, prompt_length: int,
                 direction_facts: dict[str, list[str]],
                 synonyms: dict[str, list[str]]):
        self.tok = tokenizer
        self.prompt_length = prompt_length
        # 事实表重构为 subject -> {object: set(words)}
        facts: dict[str, dict[str, set[str]]] = {}
        for key, words in direction_facts.items():
            s, o = key.split("|", 1)
            facts.setdefault(s, {})[o] = set(words)
        self.facts = facts
        # 同义词字节 -> canonical（碰撞保留先见者；同义词均 ≥2 字节）
        syn_bmap: dict[bytes, str] = {}
        for canonical, texts in synonyms.items():
            for t in texts:
                if t and (len(t) >= 2 or t in _SAFE_SINGLE_CHAR_SYN):
                    syn_bmap.setdefault(t.encode("utf-8"), canonical)
        self._syn_bmap = syn_bmap
        self._max_syn_blen = max((len(b) for b in syn_bmap), default=6)
        words_b = sorted(set(b for b, _ in _DIR_PAIRS) | set(syn_bmap))
        tok_bytes, contains, trie_root = _shared_tok_index(tokenizer, words_b)
        self._tok_bytes = tok_bytes
        self._contains = contains
        self._trie = _ByteTrie()
        self._trie.root = trie_root
        self._reset()

    # ---- 流式 JSON / 子句状态机（字节级） ----

    def _reset(self):
        self._n = 0
        self.in_string = False
        self._str_bytes = bytearray()
        self.last_closed = b""
        self.expect_value_for = None
        self.last_name_value = ""
        self.mode = "other"
        # 子句级状态（仅 spatial_note 值内维护）
        self.clause = bytearray()
        self.last_dir: str | None = None
        self.last_obj: str | None = None

    def _feed(self, data: bytes):
        for b in data:
            if self.in_string:
                if b == 0x22:  # '"'
                    self.in_string = False
                    if self.mode == "name_value":
                        self.last_name_value = bytes(self._str_bytes).decode(
                            "utf-8", errors="replace")
                    self.last_closed = bytes(self._str_bytes)
                    self._str_bytes = bytearray()
                    self.expect_value_for = None
                    self.mode = "other"
                else:
                    self._str_bytes.append(b)
                    if self.mode == "spatial_value":
                        self._clause_feed(b)
            else:
                if b == 0x22:  # '"'
                    self.in_string = True
                    self._str_bytes = bytearray()
                    if self.expect_value_for == b"name":
                        self.mode = "name_value"
                    elif self.expect_value_for in (b"spatial_note",
                                                   b"teaching_note"):
                        # ACD-v2.1：teaching_note 同为逐结构字段（主语=当前结构），
                        # Mistral 臂审计发现 45/92 残余错误藏在这里 → 纳入约束
                        self.mode = "spatial_value"
                        self.clause = bytearray()
                        self.last_dir = self.last_obj = None
                    else:
                        self.mode = "other"
                elif b == 0x3A:  # ':'
                    self.expect_value_for = self.last_closed

    def _clause_feed(self, b: int):
        """追加一个字节到当前子句，更新最近方向词/宾语（不检查违禁）。"""
        self.clause.append(b)
        clause = self.clause
        for sep in _CLAUSE_SEPS_B:
            if clause.endswith(sep):
                self.clause = bytearray()
                self.last_dir = self.last_obj = None
                return
        for wb, w in _DIR_PAIRS:
            if clause.endswith(wb):
                self.last_dir = w
                break
        hi = min(len(clause), self._max_syn_blen)
        for ln in range(hi, 1, -1):
            canonical = self._syn_bmap.get(bytes(clause[-ln:]))
            if canonical is not None:
                if canonical != self.last_name_value:
                    self.last_obj = canonical
                break

    # ---- 允许集 ----

    def _allowed_dirs(self, last_obj: str | None) -> set[str]:
        """last_obj 已知 => facts(S,O)；否则存在性并集。S 无事实 => 空集。"""
        subj_facts = self.facts.get(self.last_name_value)
        if not subj_facts:
            return set()
        if last_obj is not None:
            return set(subj_facts.get(last_obj, ()))
        out: set[str] = set()
        for words in subj_facts.values():
            out |= words
        return out

    def _objects_for(self, d: str) -> set[str]:
        return {o for o, words in
                self.facts.get(self.last_name_value, {}).items()
                if d in words}

    # ---- 候选 token 的违禁模拟 ----

    def _token_violates(self, data: bytes) -> bool:
        """把 token 字节逐字节喂入子句状态副本；若中途完成违禁方向词或
        违禁宾语结构名则返回 True。状态变化只在副本上发生。"""
        clause = bytearray(self.clause)
        last_dir, last_obj = self.last_dir, self.last_obj
        for b in data:
            clause.append(b)
            is_sep = False
            for sep in _CLAUSE_SEPS_B:
                if clause.endswith(sep):
                    clause = bytearray()
                    last_dir = last_obj = None
                    is_sep = True
                    break
            if is_sep:
                continue
            prev_dir, prev_obj = last_dir, last_obj
            for wb, w in _DIR_PAIRS:
                if clause.endswith(wb):
                    if w not in self._allowed_dirs(prev_obj):
                        return True
                    last_dir = w
                    break
            hi = min(len(clause), self._max_syn_blen)
            for ln in range(hi, 1, -1):
                canonical = self._syn_bmap.get(bytes(clause[-ln:]))
                if canonical is None:
                    continue
                if canonical != self.last_name_value:
                    if prev_dir is not None and prev_obj is None:
                        objs = self._objects_for(prev_dir)
                        if objs and canonical not in objs:
                            return True
                    last_obj = canonical
                break
        return False

    # ---- LogitsProcessor 入口 ----

    def __call__(self, input_ids: torch.LongTensor,
                 scores: torch.FloatTensor) -> torch.FloatTensor:
        seq = input_ids[0]
        # 与 AnatomyConstraintProcessor 同一约定：序列只增不减，O(1)/step
        new_tokens = seq[self.prompt_length + self._n:]
        if len(new_tokens) == 0:
            return scores
        for tid_tensor in new_tokens:
            self._feed(self._tok_bytes[int(tid_tensor.item())])
            self._n += 1
        if not self.in_string or self.mode != "spatial_value":
            return scores

        clause = bytes(self.clause)
        cand: set[int] = set()
        # 方向词候选：内含违禁词字节的 token + 跨 token 字节前缀
        banned = [wb for wb, w in _DIR_PAIRS
                  if w not in self._allowed_dirs(self.last_obj)]
        for wb in banned:
            cand |= self._contains[wb]
            for j in range(1, len(wb)):
                if clause.endswith(wb[:j]):
                    cand |= self._trie.tokens_starting_with(wb[j:])
        # 宾语候选：方向词 d 已出且尚无宾语 => 只允许 {O : d ∈ facts(S,O)}
        if self.last_dir is not None and self.last_obj is None:
            objs = self._objects_for(self.last_dir)
            if objs:
                for sb, canonical in self._syn_bmap.items():
                    if canonical == self.last_name_value or canonical in objs:
                        continue
                    cand |= self._contains[sb]
                    for j in range(1, len(sb)):
                        if clause.endswith(sb[:j]):
                            cand |= self._trie.tokens_starting_with(sb[j:])
        if not cand:
            return scores
        forbidden = {tid for tid in cand
                     if self._token_violates(self._tok_bytes[tid])}
        if not forbidden:
            return scores
        mask = torch.zeros_like(scores)
        idx = torch.tensor(sorted(forbidden), dtype=torch.long,
                           device=scores.device)
        mask.index_fill_(1, idx, float("-inf"))
        return scores + mask
