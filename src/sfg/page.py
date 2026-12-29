"""The HTML report: one self-contained page, written for someone who wants to know what they learned.

Order follows how a researcher reads: the answer, what came up and how widely, what to do about it,
then the evidence. Anything about how the tool works is folded away at the end. Everything opens
and closes without JavaScript; the script only adds comparing people by trait, tooltips, and
jumping from a quote to the moment it was said.
"""

from __future__ import annotations

import base64
from collections import Counter
from datetime import datetime
from functools import lru_cache
from html import escape as e
from pathlib import Path
from typing import Optional

from .config import PANEL_TYPES, AnyScale, CategoricalDim, PanelCategoryDim, RatingItem
from .cost import actual_cost
from .findings import (
    MOCK_NOTICE, Move, Segment, Split, answers, cautions, follow_ups, mean, movement_text, moves, notes,
    panel_text, plural, spec_text, splits, turn_of, who,
)
from .metrics import Metrics
from .panel import category_order
from .sampling import format_attr, format_range
from .session import SessionResult

MANY = 24  # above this many participants, charts show kinds of people instead of individuals
SHOWN_QUOTES = 2
SMALL_SEGMENT = 3  # averages of fewer people than this say more about the individuals than the trait

CSS = """
:root{color-scheme:light;--page:#f5f6f8;--card:#fff;--ink:#191919;--soft:#5b5f66;--line:#e3e5e9;--grid:#eceef1;--mark:#257de0;--wash:#e9f2fd;
--link:#1757ac;--before:#8b9099;--good:#0aac23;--bad:#dc3c3d;--mixed:#8b9099}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:64px}
body{margin:0;background:var(--page);color:var(--ink);font:16px/1.55 "Plus Jakarta Sans",-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;word-spacing:.07em}
.wrap{max-width:980px;margin:0 auto;padding:0 24px 72px}
a{color:var(--link)}p{margin:0}
nav{position:sticky;top:0;z-index:5;background:var(--page);border-bottom:1px solid var(--line)}
nav div{max-width:980px;margin:0 auto;padding:10px 24px;display:flex;gap:4px 20px;align-items:center;font-size:14px;overflow-x:auto;white-space:nowrap}
nav a{color:var(--soft);text-decoration:none}nav a:hover{color:var(--ink)}
button{font:inherit;color:var(--ink);background:var(--card);border:1px solid var(--line);border-radius:8px;padding:5px 12px;cursor:pointer}
button:hover{border-color:var(--before)}nav button{margin-left:auto;font-size:13px}
header{padding:36px 0 0}.kind{color:var(--soft);font-size:14px}
h1{font-size:19px;font-weight:600;margin:2px 0 0;line-height:1.35}
h2{font-size:22px;margin:52px 0 4px;line-height:1.3;letter-spacing:-.01em}h3{font-size:17px;margin:0;line-height:1.4}h4{font-size:14px;margin:20px 0 6px}
.lead,.answer p,.theme p,.said,li{text-wrap:pretty}.lead{color:var(--soft);margin:0 0 16px;max-width:720px}.soft{color:var(--soft)}.small{font-size:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:22px 24px}
.answer{margin-top:20px;padding:28px 30px}.answer .q{color:var(--soft);max-width:760px}
.answer p.headline{font-size:30px;line-height:1.25;font-weight:680;letter-spacing:-.012em;margin:14px 0 12px;max-width:820px;text-wrap:balance}
.answer .summary{font-size:17px;max-width:760px}
.theme{display:grid;grid-template-columns:176px 1fr;gap:28px;padding:24px 0;border-top:1px solid var(--line)}.theme:first-child{border-top:0;padding-top:0}.theme:last-child{padding-bottom:0}
.theme h3+p,.topic .asked{margin-top:3px}.count{font-size:15px}.count strong{font-size:28px;font-weight:680;letter-spacing:-.02em;margin-right:2px}
.dots{display:flex;flex-wrap:wrap;gap:4px;margin:8px 0 12px;max-width:152px}.dots i{width:9px;height:9px;border-radius:50%;background:#d9dce1}.dots i.on{background:var(--mark)}
.meter{height:8px;border-radius:4px;background:#cce3fd;margin:10px 0 12px;overflow:hidden}.meter i{display:block;height:100%;background:var(--mark);border-radius:4px}
.tone{display:inline-flex;align-items:center;gap:6px;font-size:13px;color:var(--soft)}.tone i{font-style:normal;width:16px;height:16px;border-radius:50%;color:#fff;text-align:center;line-height:16px;font-size:12px;font-weight:700}
.tone .positive{background:#008a17}.tone .negative{background:var(--bad)}.tone .mixed{background:#6b7079}
.why{margin-top:10px;padding-left:14px;border-left:3px solid var(--mark)}.why b{font-weight:650}
blockquote{margin:14px 0 0;font-size:15px}blockquote .by{display:block;color:var(--soft);font-size:13.5px;margin-top:2px}
blockquote .by a{color:var(--soft)}blockquote .by a:hover{color:var(--link)}
details>summary{cursor:pointer;color:var(--link);font-size:14.5px;width:fit-content}details>summary:hover{text-decoration:underline}
.theme details,.topic details{margin-top:14px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:14px}.cols>.card:only-child{grid-column:1/-1}
ul.plain,ol.plain{margin:10px 0 0;padding-left:20px}.plain li{margin:8px 0}
code{background:#eef0f3;padding:2px 6px;border-radius:5px;font-size:13px;overflow-wrap:anywhere}
.follow{list-style:none;padding:0;margin:10px 0 0}.follow li{padding:10px 0;border-top:1px solid var(--grid)}.follow li:first-child{border-top:0}
.topic{padding:20px 0;border-top:1px solid var(--line)}.topic:first-child{border-top:0;padding-top:0}.topic:last-child{padding-bottom:0}
.topic .asked{color:var(--soft);font-size:15px}.topic .said{margin-top:8px}
.talk{margin-top:10px;padding:4px 18px 14px;background:var(--page);border-radius:8px;font-size:15px}.talk p{margin-top:10px}.talk .mod{color:var(--soft)}.talk .used{box-shadow:inset 3px 0 var(--mark);padding-left:12px;margin-left:-12px}
.talk p:target,.talk p.here{background:var(--wash);border-radius:4px}
.pick{display:none;flex-wrap:wrap;gap:8px;align-items:center;margin:0 0 16px;font-size:14px}.js .pick{display:flex}html:not(.js) .js-only{display:none}.pick button[aria-pressed=true]{background:var(--ink);border-color:var(--ink);color:#fff}
.scroll{overflow-x:auto;position:relative}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--grid);vertical-align:top}th{color:var(--soft);font-weight:600}
.grid{table-layout:fixed}.grid th,.grid td{text-align:center;padding:9px 3px;vertical-align:middle;font-size:13px}.grid thead th{font-weight:500;vertical-align:bottom}
.grid .row{position:sticky;left:0;z-index:1;background:var(--card);width:250px;text-align:left;padding-right:14px;color:var(--ink);font-weight:500;font-size:14px;line-height:1.35}
.grid .seg{color:var(--ink);font-weight:600;border-bottom:0;padding-bottom:0;line-height:1.3}.grid .start{border-left:1px solid var(--line)}
.grid.tight thead .name span{writing-mode:vertical-rl;transform:rotate(180deg)}
.dot{display:inline-block;width:14px;height:14px;border-radius:50%;background:var(--mark)}.none{display:inline-block;width:5px;height:5px;border-radius:50%;background:#d0d3d9}.dot,.none{vertical-align:middle}
td.share{font-variant-numeric:tabular-nums;border:2px solid var(--card);border-radius:6px}
[data-tip]{cursor:default}[data-tip]:focus{outline:2px solid var(--link);outline-offset:-2px}
#tip{position:fixed;z-index:9;max-width:300px;background:#191919;color:#fff;font-size:13.5px;line-height:1.45;padding:8px 12px;border-radius:8px;pointer-events:none}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
.moves{margin-top:10px}.moves .r,.moves .axis{display:grid;grid-template-columns:170px 1fr 118px;gap:16px;align-items:center}
.moves summary{color:inherit;width:auto;font-size:14.5px;list-style:none;border-radius:6px}.moves summary::-webkit-details-marker{display:none}.moves summary:hover{text-decoration:none;background:var(--page)}
.moves .axis{font-size:12.5px;color:var(--soft)}.ends{display:flex;justify-content:space-between;gap:20px}.ends span:last-child{text-align:right}
.track{position:relative;height:30px;margin:0 9px}.track u{position:absolute;top:0;bottom:0;width:1px;background:var(--grid)}
.track s{position:absolute;top:14px;height:2px;background:var(--before)}
.track b,.key b{border-radius:50%;width:12px;height:12px}.track b{position:absolute;top:9px;margin-left:-6px;box-shadow:0 0 0 2px var(--card)}
.b0{background:var(--card);border:2px solid var(--before)}.b1{background:var(--mark)}
.r>div:first-child{line-height:1.3}.val{white-space:nowrap;font-variant-numeric:tabular-nums;color:var(--soft);font-size:13.5px}.val strong{color:var(--ink)}
.moves .head{font-weight:600;font-size:14px;margin:18px 0 2px}.moves .head span{font-weight:400;color:var(--soft)}
.reasons{margin:2px 0 12px 186px;font-size:14px;color:var(--soft)}.reasons p{margin-top:4px}
.key{display:flex;gap:18px;font-size:13px;color:var(--soft);margin:12px 0}.key span{display:inline-flex;align-items:center;gap:7px}.key b{display:inline-block}
.sec{border-top:1px solid var(--line);margin-top:26px;padding-top:24px}
.card.fold{padding:0;margin-top:10px}.fold>summary{padding:16px 24px;width:auto;font-size:16px;font-weight:600;color:var(--ink)}.fold>summary span{font-weight:400;color:var(--soft);font-size:14.5px}.fold>div{padding:0 24px 24px}
.mix{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:8px 36px;margin-bottom:20px}
.bar{display:grid;grid-template-columns:130px 1fr 24px;gap:10px;align-items:center;font-size:13.5px;margin:5px 0;line-height:1.3}.bar i{height:12px;background:var(--mark);border-radius:0 4px 4px 0;min-width:2px}.bar b{font-weight:500;font-variant-numeric:tabular-nums}
.people{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:12px}.person{border:1px solid var(--line);border-radius:10px;padding:16px;font-size:14px}.person p{margin-top:8px}.person dl{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:2px 12px;margin:10px 0 0;color:var(--soft);font-size:13px}.person dd{margin:0;text-align:right;color:var(--ink)}
footer{margin-top:40px;color:var(--soft);font-size:13.5px}
[hidden]{display:none!important}
@media screen and (max-width:720px){.wrap{padding:0 16px 48px}nav div{padding:10px 16px}nav button{margin-left:0}.answer{padding:22px 18px}.answer p.headline{font-size:24px}.card{padding:18px}.theme{grid-template-columns:1fr;gap:12px}.dots{max-width:none}.cols{grid-template-columns:1fr}
.moves .r,.moves .axis{grid-template-columns:96px 1fr 62px;gap:8px}.reasons{margin-left:0}.grid .row{width:140px;font-size:13px;padding-right:8px}.fold>summary{padding:16px 18px}.fold>div{padding:0 18px 18px}.fold table{display:block;overflow-x:auto}}
@media print{body{background:#fff;print-color-adjust:exact;-webkit-print-color-adjust:exact}nav,.pick{display:none!important}
.wrap{max-width:none;padding:0;zoom:.74}header{padding:0}h2,h3,h4,h3+p,h4+p,.head,.axis,.key{break-after:avoid}.theme,.topic,blockquote,.answer,.cols>.card,.grid tr,.rated,.person{break-inside:avoid}.grid .row{position:static}.scroll{overflow:visible}}
"""

JS = """
(function(){
var d=document,root=d.documentElement;root.classList.add('js');
d.querySelectorAll('.pick button').forEach(function(b){b.addEventListener('click',function(){
  d.querySelectorAll('.pick button').forEach(function(x){x.setAttribute('aria-pressed',x===b)});
  d.querySelectorAll('[data-view]').forEach(function(v){v.hidden=v.dataset.view!==b.dataset.by});
})});
var all=d.getElementById('all');if(all)all.addEventListener('click',function(){
  var open=all.dataset.open!=='1';all.dataset.open=open?'1':'';all.textContent=open?'Collapse all':'Expand all';
  d.querySelectorAll('details').forEach(function(x){x.open=open});
});
function reveal(){var t=location.hash&&d.getElementById(decodeURIComponent(location.hash.slice(1)));if(!t)return;
  if(t.tagName==='DETAILS')t.open=true;
  for(var p=t.parentElement;p;p=p.parentElement)if(p.tagName==='DETAILS')p.open=true;
  t.scrollIntoView({block:t.tagName==='P'?'center':'start'});}
addEventListener('hashchange',reveal);
d.addEventListener('click',function(ev){var a=ev.target.closest('a[href^="#"]');if(a&&a.getAttribute('href')===location.hash){ev.preventDefault();reveal();}});
reveal();
var tip=d.createElement('div');tip.id='tip';tip.hidden=true;d.body.appendChild(tip);
function show(ev){var c=ev.target.closest&&ev.target.closest('[data-tip]');if(!c){tip.hidden=true;return;}
  tip.textContent=c.dataset.tip;tip.hidden=false;var r=c.getBoundingClientRect(),w=tip.offsetWidth,h=tip.offsetHeight;
  tip.style.left=Math.max(8,Math.min(innerWidth-w-8,r.left+r.width/2-w/2))+'px';
  tip.style.top=(r.bottom+h+14<innerHeight?r.bottom+6:r.top-h-6)+'px';}
d.addEventListener('mouseover',show);d.addEventListener('focusin',show);addEventListener('scroll',function(){tip.hidden=true},true);
})();
"""

# Plus Jakarta Sans (SIL Open Font License, see data/fonts/OFL.txt), built into every report so it
# looks the same offline and in an email attachment. Other scripts fall back to the reader's own fonts.
FONTS = Path(__file__).parent / "data" / "fonts"
FONT_FILES = {
    "PlusJakartaSans-latin-ext.woff2": (
        "U+D, U+20, U+A0, U+100-130, U+132-148, U+14A-151, U+154-17E, U+18F, U+192, U+1A0-1A1, U+1AF-1B0, "
        "U+1C4-1CC, U+1E6-1E7, U+1EA-1EB, U+1FA-21B, U+22A-22D, U+230-233, U+237, U+259, U+2C7, U+2DD, "
        "U+300-301, U+303-304, U+308-309, U+323, U+1E08-1E09, U+1E0C-1E0F, U+1E14-1E17, U+1E1C-1E1D, "
        "U+1E20-1E21, U+1E24-1E25, U+1E2A-1E2B, U+1E2E-1E2F, U+1E36-1E37, U+1E3A-1E3B, U+1E42-1E49, "
        "U+1E4C-1E53, U+1E5A-1E5B, U+1E5E-1E69, U+1E6C-1E6F, U+1E78-1E7B, U+1E80-1E85, U+1E8E-1E8F, "
        "U+1E92-1E93, U+1E97, U+1E9E, U+1EF2-1EF9, U+2020, U+20A1, U+20A3-20A4, U+20A6-20AB, U+20AD-20AE, "
        "U+20B1-20B5, U+20B8-20BA, U+20BC-20BF, U+2113"
    ),
    "PlusJakartaSans-latin.woff2": (
        "U+D, U+20-7E, U+A0-AC, U+AE-FF, U+131, U+152-153, U+1FA-1FB, U+22A-22D, U+2C6, U+2DA, U+2DC, "
        "U+300-304, U+308-30A, U+323, U+327, U+1E08-1E09, U+1E2E-1E2F, U+1E4C-1E4F, U+1EA0-1EA1, "
        "U+1EA4-1EAD, U+1EB8-1EB9, U+1EBE-1EC7, U+1ECC-1ECD, U+1ED0-1ED9, U+2002, U+2009, U+200B, "
        "U+2013-2014, U+2018-201A, U+201C-201E, U+2022, U+2026, U+2032-2033, U+2039-203A, U+2044, U+20AC, "
        "U+2122, U+2191, U+2193, U+2212, U+2215"
    ),
}


@lru_cache(maxsize=1)
def _font_css() -> str:
    return "".join(
        '@font-face{font-family:"Plus Jakarta Sans";font-weight:200 800;font-display:swap;'
        f"src:url(data:font/woff2;base64,{base64.b64encode((FONTS / name).read_bytes()).decode()}) format('woff2');unicode-range:{used_for}}}"
        for name, used_for in FONT_FILES.items()
    )


TONES = {"positive": ("+", "Positive"), "negative": ("−", "Negative"), "mixed": ("±", "Mixed")}


def _list(items: list[str], tag: str = "ul") -> str:
    return f'<{tag} class="plain">' + "".join(f"<li>{e(i)}</li>" for i in items) + f"</{tag}>"


# -- themes ------------------------------------------------------------------------


def _themes(result: SessionResult) -> str:
    people = {p.name: p for p in result.personas}
    n = len(result.personas)
    rows = []
    tones_differ = len({t.tone for t in result.analysis.themes}) > 1  # one label on everything says nothing
    for t in result.analysis.themes:
        quotes = []
        for q in t.quotes:
            person, turn = people.get(q.speaker), turn_of(result, q.speaker, q.quote)
            about = who(result.study, person, result.personas) if person else ""
            link = f' · <a href="#t{turn}">view in transcript</a>' if turn is not None else ""
            quotes.append(f'<blockquote>“{e(q.quote)}”<span class="by">{e(q.speaker)}{e(", " + about) if about else ""}{link}</span></blockquote>')
        more = quotes[SHOWN_QUOTES:]
        rest = f"<details><summary>{plural(len(more), 'more quote')}</summary>{''.join(more)}</details>" if more else ""
        k = len(t.people)
        if n <= MANY:
            picture = '<div class="dots" aria-hidden="true">' + "".join(f'<i{" class=on" if i < k else ""}></i>' for i in range(n)) + "</div>"
        else:
            picture = f'<div class="meter" aria-hidden="true"><i style="width:{100 * k / n:.0f}%"></i></div>'
        count = f'<div class="count"><strong>{k}</strong> of {n} people</div>{picture}'
        icon, word = TONES.get(t.tone, TONES["mixed"])
        tone = f'<span class="tone"><i class="{t.tone if t.tone in TONES else "mixed"}" aria-hidden="true">{icon}</i>{word}</span>' if tones_differ else ""
        why = f'<p class="why"><b>Relevance:</b> {e(t.meaning)}</p>' if t.meaning else ""
        rows.append(
            f'<article class="theme"><div>{count}{tone}</div><div><h3>{e(t.title)}</h3><p>{e(t.description)}</p>{why}'
            f'{"".join(quotes[:SHOWN_QUOTES])}{rest}</div></article>'
        )
    if not rows:
        return '<div class="card"><p>No themes could be supported with a quote from the transcript. The full transcript is below.</p></div>'
    return f'<div class="card">{"".join(rows)}</div>'


# -- what next ---------------------------------------------------------------------


def _next(result: SessionResult, folder: str) -> str:
    a, cards = result.analysis, []
    if a.next_steps:
        cards.append(f"<div class='card'><h3>Suggested actions</h3>{_list(a.next_steps, 'ol')}</div>")
    if a.open_questions:
        cards.append(f"<div class='card'><h3>Open questions</h3>{_list(a.open_questions)}</div>")
    people = follow_ups(result)
    if people:
        rows = "".join(f'<li><a href="#p-{e(f.person.id)}"><strong>{e(f.person.name)}</strong></a>. {e(f.reason)}.</li>' for f in people)
        cards.append(
            f"<div class='card' style='grid-column:1/-1'><h3>Suggested follow-up interviews</h3><ul class='follow'>{rows}</ul>"
            f"<p class='soft small' style='margin-top:8px'>To interview someone, run this in the terminal: <code>sfg ask {e(folder or '<this run folder>')} -p \"{e(people[0].person.name)}\"</code></p></div>"
        )
    return f'<h2 id="next">Next steps</h2><div class="cols" style="margin-top:14px">{"".join(cards)}</div>' if cards else ""


# -- question by question -------------------------------------------------------------


def _questions(result: SessionResult) -> str:
    said, used = answers(result), set()
    for t in result.analysis.themes:
        used |= {turn_of(result, q.speaker, q.quote) for q in t.quotes}
    groups = sorted({p.group for p in result.personas})
    rows = []
    for i, topic in enumerate(result.study.guide):
        talks = []
        for g in groups:
            lines = [(k, t) for k, t in enumerate(result.turns) if t.group == g and t.topic == i]
            if not lines:
                continue
            body = "".join(
                f'<p id="t{k}" class="mod"><b>Moderator:</b> {e(t.text)}</p>' if t.kind == "moderator"
                else f'<p id="t{k}"{" class=used" if k in used else ""}><b>{e(t.speaker)}:</b> {e(t.text)}</p>'
                for k, t in lines
            )
            replies = plural(sum(t.kind == "participant" for _, t in lines), "reply", "replies")
            name = f"Group {g} transcript" if len(groups) > 1 else "Transcript"
            talks.append(f'<details><summary>{name} ({replies})</summary><div class="talk">{body}</div></details>')
        answer = f'<p class="said">{e(said[i])}</p>' if i in said else ""
        rows.append(f'<article class="topic"><h3>{e(topic.title)}</h3><p class="asked">“{e(topic.question)}”</p>{answer}{"".join(talks)}</article>')
    return f'<div class="card">{"".join(rows)}</div>'


# -- comparing people ------------------------------------------------------------------


def _everyone(result: SessionResult) -> Split:
    return Split("_all", "everyone", [Segment("", list(result.personas))])


def _matrix_people(result: SessionResult, split: Split) -> str:
    people = [p for s in split.segments for p in s.people]
    starts = {s.people[0].id for s in split.segments[1:]}
    edge = lambda p: " start" if p.id in starts else ""  # noqa: E731
    top = ""
    if split.key != "_all":
        top = '<tr><th class="row"></th>' + "".join(
            f'<th class="seg{" start" if i else ""}" colspan="{len(s.people)}">{e(s.label)}</th>' for i, s in enumerate(split.segments)
        ) + "</tr>"
    names = '<tr><th class="row">Theme</th>' + "".join(f'<th class="name{edge(p)}"><span>{e(p.name)}</span></th>' for p in people) + "</tr>"
    body = ""
    for t in result.analysis.themes:
        said = {}
        for q in t.quotes:
            said.setdefault(q.speaker, q.quote)
        cells = ""
        for p in people:
            if p.name in said:
                cells += f'<td class="{edge(p).strip()}" tabindex="0" data-tip="{e(p.name)}: “{e(said[p.name])}”"><i class="dot"></i><span class="sr">yes</span></td>'
            else:
                cells += f'<td class="{edge(p).strip()}"><i class="none"></i><span class="sr">no</span></td>'
        body += f'<tr><th class="row" scope="row">{e(t.title)}</th>{cells}</tr>'
    tight = len(people) > 12 or max(len(p.name) for p in people) > 8  # turn names sideways when they'd collide
    width = 200 + len(people) * (34 if tight else 54)  # narrower screens scroll instead of squeezing
    return f'<table class="grid{" tight" if tight else ""}" style="min-width:{width}px"><thead>{top}{names}</thead><tbody>{body}</tbody></table>'


def _matrix_shares(result: SessionResult, split: Split) -> str:
    """For big studies: the share of each kind of person who raised each theme. One hue, darker is more."""
    ramp = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#257de0", "#1757ac"]
    head = '<tr><th class="row">Theme</th>' + "".join(f"<th>{e(s.label or 'Everyone')}<br>{plural(len(s.people), 'person', 'people')}</th>" for s in split.segments) + "</tr>"
    body = ""
    for t in result.analysis.themes:
        cells = ""
        for s in split.segments:
            k = sum(p.name in t.people for p in s.people)
            share = k / len(s.people)
            step = 0 if not k else min(5, 1 + int(share * 5))
            cells += f'<td class="share" style="background:{ramp[step]};color:{"#fff" if step >= 4 else "#191919"}" tabindex="0" data-tip="{k} of {len(s.people)}">{share:.0%}</td>'
        body += f'<tr><th class="row" scope="row">{e(t.title)}</th>{cells}</tr>'
    return f'<table class="grid"><thead>{head}</thead><tbody>{body}</tbody></table>'


def _track(item: RatingItem, pre: float, post: float) -> str:
    at = lambda v: 100 * (v - item.low) / (item.high - item.low)  # noqa: E731
    lines = "".join(f'<u style="left:{at(v):.1f}%"></u>' for v in range(item.low, item.high + 1)) if item.high - item.low <= 12 else ""
    a, b = at(pre), at(post)
    dots = f'<b class="b1" style="left:{b:.1f}%"></b>'
    if abs(a - b) > 0.01:
        dots = f'<s style="left:{min(a, b):.1f}%;width:{abs(a - b):.1f}%"></s><b class="b0" style="left:{a:.1f}%"></b>' + dots
    return f'<div class="track" aria-hidden="true">{lines}{dots}</div>'


def _value(pre: str, post: str) -> str:
    return f'<div class="val"><strong>{post}</strong>, same</div>' if pre == post else f'<div class="val">{pre} → <strong>{post}</strong></div>'


def _person_row(item: RatingItem, m: Move) -> str:
    reasons = "".join(
        f"<p>{label}: {e(text)}</p>" for label, text in ((f"Before ({m.pre})", m.why_pre), (f"After ({m.post})", m.why_post)) if text
    )
    return (
        f'<details><summary class="r"><div>{e(m.person.name)}</div>{_track(item, m.pre, m.post)}{_value(str(m.pre), str(m.post))}</summary>'
        f'<div class="reasons">{reasons or "<p>No reason given.</p>"}</div></details>'
    )


def _ratings_view(result: SessionResult, item: RatingItem, ms: list[Move], split: Split) -> str:
    big = len(ms) > MANY
    axis = (
        f'<div class="axis"><div></div><div class="ends"><span>{item.low} = {e(item.low_label)}</span>'
        f'<span>{item.high} = {e(item.high_label)}</span></div><div></div></div>'
    )
    out = [axis]
    for s in split.segments:
        ids = {p.id for p in s.people}
        mine = sorted((m for m in ms if m.person.id in ids), key=lambda m: (m.pre, m.post, m.person.name))
        if not mine:
            continue
        pre, post = mean([m.pre for m in mine]), mean([m.post for m in mine])
        if big:
            label = f'{e(s.label or "Everyone")} <span class="soft small">({len(mine)})</span>'
            out.append(f'<div class="r"><div>{label}</div>{_track(item, pre, post)}{_value(f"{pre:.1f}", f"{post:.1f}")}</div>')
            continue
        if s.label:
            average = f"average {pre:.1f} → {post:.1f}" if len(mine) >= SMALL_SEGMENT else f"only {plural(len(mine), 'person', 'people')}, no average shown"
            out.append(f'<div class="head">{e(s.label)} <span>· {average}</span></div>')
        out += [_person_row(item, m) for m in mine]
    return f'<div class="moves">{"".join(out)}</div>'


def _spread(item: RatingItem, ms: list[Move]) -> str:
    """How many people chose each answer, for studies too big to list everyone."""
    pre, post = Counter(m.pre for m in ms), Counter(m.post for m in ms)
    rows = "".join(f"<tr><td>{v}</td><td>{pre[v]}</td><td>{post[v]}</td></tr>" for v in range(item.high, item.low - 1, -1))
    return f"<details><summary>How many people chose each answer</summary><table><tr><th>Answer</th><th>Before</th><th>After</th></tr>{rows}</table></details>"


def _compare(result: SessionResult) -> str:
    study = result.study
    rated = [(item, moves(result, item)) for item in study.ratings]
    rated = [(item, ms) for item, ms in rated if ms]
    show_matrix = bool(result.analysis.themes)
    if not show_matrix and not rated:
        return ""
    views = [_everyone(result), *splits(result)]
    big = len(result.personas) > MANY

    def each(draw) -> str:
        return "".join(f'<div data-view="{e(v.key)}"{"" if i == 0 else " hidden"}>{draw(v)}</div>' for i, v in enumerate(views))

    pick = ""
    if len(views) > 1:
        buttons = "".join(
            f'<button type="button" data-by="{e(v.key)}" aria-pressed="{"true" if i == 0 else "false"}">{e(v.label[:1].upper() + v.label[1:])}</button>'
            for i, v in enumerate(views)
        )
        pick = f'<div class="pick" role="group" aria-label="Compare people by"><span class="soft">Compare by</span>{buttons}</div>'
    parts = []
    if show_matrix:
        how = "The share of each group that mentioned the theme." if big else "A blue dot means the participant mentioned the theme. Hover over it, or tap it, to read the quote."
        parts.append(f'<h3>Themes by participant</h3><p class="soft small" style="margin-bottom:10px">{how}</p><div class="scroll">{each(lambda v: _matrix_shares(result, v) if big else _matrix_people(result, v))}</div>')
    if rated:
        intro = "Participants answered privately before the discussion and again at the end."
        if not big:
            intro += " Click a row to see their reasons."
        key = '<div class="key"><span><b class="b0"></b>Before</span><span><b class="b1"></b>After</span></div>'
        charts = ""
        for item, ms in rated:
            charts += (
                f'<section class="rated"><h4>{e(item.question)}</h4><p class="small">{e(movement_text(ms, item))}</p>{key}'
                f"{each(lambda v, item=item, ms=ms: _ratings_view(result, item, ms, v))}{_spread(item, ms) if big else ''}</section>"
            )
        parts.append(f'<h3>Ratings before and after the discussion</h3><p class="soft small">{intro}</p>{charts}')
    small = "" if big else " The groups are small, so differences between them are only indicative."
    body = "".join(p if i == 0 else f'<div class="sec">{p}</div>' for i, p in enumerate(parts))
    return f'<h2 id="people">Comparing participants</h2><p class="lead">Use the buttons to compare participants by background or attitude.{small}</p><div class="card">{pick}{body}</div>'


# -- folded away ------------------------------------------------------------------------


def _bars(label: str, counts: list[tuple[str, int]]) -> str:
    peak = max(n for _, n in counts) or 1
    rows = "".join(f'<div class="bar"><span>{e(k)}</span><i style="width:{100 * n / peak:.0f}%"></i><b>{n}</b></div>' for k, n in counts)
    return f"<div><h4>{e(label[:1].upper() + label[1:])}</h4>{rows}</div>"


def _room(result: SessionResult) -> str:
    study, people = result.study, result.personas
    mix = []
    for d in study.population:
        values = [p.attributes[d.name] for p in people]
        if isinstance(d, AnyScale):
            c = Counter(values)
            ends = {d.low: f"{d.low} ({d.low_label})", d.high: f"{d.high} ({d.high_label})"}
            mix.append(_bars(d.display, [(ends.get(v, str(v)), c[v]) for v in range(d.low, d.high + 1)]))
        elif isinstance(d, (CategoricalDim, PanelCategoryDim)):
            order = list(d.options) if isinstance(d, CategoricalDim) else category_order(set(values))
            c = Counter(str(v) for v in values)
            mix.append(_bars(d.display, [(str(o), c[str(o)]) for o in order]))
        else:
            mix.append(f"<div><h4>{e(d.display[:1].upper() + d.display[1:])}</h4><p class='small'>{e(format_range(d, min(values), max(values)))}</p></div>")
    if result.panel:
        note = "Each person is based on one member of the panel described under Method. The paragraph on each card was written by the model to fit that record."
        if any(d.type not in PANEL_TYPES for d in study.population):
            note += " Traits the panel doesn't cover were drawn from the numbers in the study file."
    else:
        note = "Participants are AI-generated. Their traits were drawn from the population in the study file, and the model wrote a background to match."
    cards = ""
    for p in people:
        traits = "".join(f"<dt>{e(d.display)}</dt><dd>{e(format_attr(d, p.attributes[d.name]))}</dd>" for d in study.population)
        where = f"Group {p.group}" + (f" · panel member {p.panel_id}" if p.panel_id else "")
        cards += f'<div class="person" id="p-{e(p.id)}"><strong>{e(p.name)}</strong> <span class="soft">{e(where)}</span><p>{e(p.backstory)}</p><dl>{traits}</dl></div>'
    return f'<p class="soft small">{note}</p><div class="mix">{"".join(mix)}</div><div class="people">{cards}</div>'


def _trust(metrics: Metrics) -> str:
    warn, info = cautions(metrics), notes(metrics)
    out = "<p>AI participants tend to agree with each other, give moderate answers, and move toward the group. These checks look for that in every session.</p>"
    if warn:
        out += f"<h4>Issues</h4>{_list(warn)}"
    if info:
        out += f"<h4>Notes</h4>{_list(info)}"
    if not warn and not info:
        out += "<h4>No issues found.</h4>"
    rows = "".join(
        f"<tr><td>{e(it.label)}</td><td>{e(f['label'])}</td><td>{'higher' if f['direction'] == 'positive' else 'lower'}</td>"
        f"<td>{'could not tell' if f['rho'] is None else 'yes' if f['ok'] else 'no'}</td><td>{'' if f['rho'] is None else format(f['rho'], '+.2f')}</td></tr>"
        for it in metrics.items for f in it.anchor_fidelity
    )
    if rows:
        out += (
            "<h4>Expected links between traits and ratings</h4><table><tr><th>Rating</th><th>More of this trait</th><th>Expected rating</th>"
            f"<th>Found</th><th>Rank correlation</th></tr>{rows}</table>"
        )
    compared = "".join(
        f"<tr><td>{e(it.label)}</td><td>{it.pre['mean']:.1f}</td><td>{it.benchmark['human_mean']:.1f}</td>"
        f"<td>{it.benchmark['synthetic_sd']:.1f}</td><td>{it.benchmark['human_sd']:.1f}</td><td>{1 - it.benchmark['tvd']:.0%}</td></tr>"
        for it in metrics.items if it.benchmark
    )
    if compared:
        out += (
            "<h4>Compared with your survey data</h4><table><tr><th>Rating</th><th>Average here</th><th>Average in survey</th>"
            f"<th>Spread here</th><th>Spread in survey</th><th>Overlap</th></tr>{compared}</table>"
        )
    return out


def _method(result: SessionResult) -> str:
    study = result.study
    opening = "Participants read the description above first" if study.stimulus else "Participants knew the topic beforehand"
    if study.ratings:
        opening += " and gave private ratings"
    protocol = f"{opening}. An AI moderator then worked through the discussion guide. Each question to the whole group was answered separately before people heard each other."
    if study.ratings:
        protocol += " At the end everyone saw the full discussion and rated again in private."
    protocol += " An AI analyst wrote the findings. Every quote was checked word for word against the conversation, and then checked again to see that it supports the theme. The number of people behind each theme is counted from the quotes that pass."
    spec = "".join(f"<tr><td>{e(d.display)}</td><td>{e(spec_text(d))}</td></tr>" for d in study.population)
    models = ", ".join(f"{k}: {v}" for k, v in result.models.items())
    usage = ""
    if result.usage and result.provider != "mock":
        rows = "".join(f"<tr><td>{e(m)}</td><td>{u['calls']}</td><td>{u['input']:,}</td><td>{u['output']:,}</td></tr>" for m, u in result.usage.items())
        spent = actual_cost(result.usage)
        cost = f"<p class='soft small' style='margin-top:8px'>About ${spent:.2f} at list prices.</p>" if spent is not None else ""
        usage = f"<h4>Model usage</h4><table><tr><th>Model</th><th>Calls</th><th>Tokens in</th><th>Tokens out</th></tr>{rows}</table>{cost}"
    panel = f"<p>{e(panel_text(result.panel))}</p>" if result.panel else ""
    return (
        f"<h4>{'What participants reacted to' if study.stimulus else 'What the group talked about'}</h4><p>{e(study.stimulus or study.topic)}</p>"
        f"<h4>The session</h4><p>{protocol}</p><h4>Who was recruited</h4>{panel}<table><tr><th>Trait</th><th>Target mix</th></tr>{spec}</table>"
        f"{usage}<p class='soft small' style='margin-top:14px'>{e(result.provider)} ({e(models)}), seed {study.seed}</p>"
    )


# -- the page -----------------------------------------------------------------------------


def _when(finished: str) -> str:
    try:
        d = datetime.fromisoformat(finished)
    except ValueError:
        return ""
    return f"{d.day} {d:%B %Y}"


def report_html(result: SessionResult, metrics: Metrics, folder: Optional[str] = None) -> str:
    study, a = result.study, result.analysis
    n, warn = len(result.personas), cautions(metrics)
    kind = " · ".join(x for x in (
        "Synthetic focus group", f"{n} AI participants in {plural(study.groups, 'group')}", _when(result.finished)) if x)
    mock = f"<br>{e(MOCK_NOTICE)}" if result.provider == "mock" else ""
    split = f'<div class="card" style="margin-top:14px"><h3>Differences of opinion</h3>{_list(a.disagreements)}</div>' if a.disagreements else ""
    nxt, compare = _next(result, folder or ""), _compare(result)
    menu = [("answer", "Summary"), ("themes", "Themes"), ("next", "Next steps"), ("questions", "Responses"), ("people", "Comparison"), ("room", "Participants"), ("trust", "Reliability")]
    links = "".join(f'<a href="#{k}">{v}</a>' for k, v in menu if not (k == "next" and not nxt) and not (k == "people" and not compare))
    verdict = plural(len(warn), "issue") + " found" if warn else "no issues found"

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(study.title)} · Synthetic focus group</title><style>{_font_css()}{CSS}</style></head>
<body><nav><div>{links}<button type="button" id="all" class="js-only">Expand all</button></div></nav>
<div class="wrap">
<header id="answer"><div class="kind">{e(kind)}</div><h1>{e(study.title)}</h1>
<div class="card answer"><p class="q">{e(study.objective)}</p><p class="headline">{e(a.headline)}</p><p class="summary">{e(a.summary)}</p></div></header>

<h2 id="themes">Main themes</h2><p class="lead">Listed by how many participants mentioned each one. Quotes are taken directly from the transcript.</p>
{_themes(result)}{split}

{nxt}

<h2 id="questions">Responses by question</h2><p class="lead">A summary of the answers to each question, followed by the transcript. Lines quoted in this report have a blue bar beside them.</p>
{_questions(result)}

{compare}

<h2>About this study</h2><p class="lead">Participants, reliability checks, and method.</p>
<details class="card fold" id="room"><summary>Participants <span>· {n}</span></summary><div>{_room(result)}</div></details>
<details class="card fold" id="trust"><summary>Reliability checks <span>· {verdict}</span></summary><div>{_trust(metrics)}</div></details>
<details class="card fold" id="method"><summary>Method</summary><div>{_method(result)}</div></details>

<footer>Made with synthetic-focus-group. Participants are AI-generated, so check findings with real people before relying on them.{mock}</footer>
</div><script>{JS}</script></body></html>"""
