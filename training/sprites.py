"""Original pixel stencils and part-aware caption pairs, not downsampled photos or game files."""
from __future__ import annotations

import itertools

import numpy as np
from PIL import Image

# Base, lit plane, specular, shadow. A different ramp for each component.
RAMPS = [
    ('红', 'red', '红宝石', 'ruby', 'bd293b f5533e ffc594 681f39'),
    ('蓝', 'blue', '蓝宝石', 'sapphire', '3050c5 508df0 b1ebff 232c69'),
    ('绿', 'green', '翡翠', 'jade', '219154 50d071 c2ffac 145043'),
    ('金', 'golden', '黄金', 'gold', 'e69929 ffce45 fff6b1 925023'),
    ('紫', 'purple', '紫水晶', 'amethyst', '8543bb c479ee f9d7ff 502665'),
    ('银白', 'silvery white', '白银', 'silver', 'a5b2be dbe4e4 fffff7 505b74'),
    ('青', 'turquoise', '海蓝石', 'aquamarine', '1fa9ad 4ce1cb d1fff4 15516c'),
    ('黑', 'black', '黑曜石', 'obsidian', '352f48 534d6a 9287ac 211d33'),
]

# Each mini drawing is centered on the 16px grid. First component: 1,2,3,4. Second: a,b,c,d.
# Dark ink is generated on the four-neighbor exterior only. No interpolation or soft edges.
DRAWINGS = [
    ('剑', 'sword', '剑刃', 'blade', '剑柄', 'hilt', '''
............32
...........321
..........3214
.........3214.
........3214..
.......3214...
..c...3214....
..bb.3214.....
...bb214......
....cba.......
...badba......
..bad..aa.....
.cad....d.....
.ba...........
'''),
    ('战斧', 'battle axe', '斧刃', 'axe head', '斧柄', 'handle', '''
.......3..c...
......32.baa..
.....322bad...
....32221d....
....222114....
.....211114...
......141114.2
.....bad.11111
....bad...414.
...bad........
..bad.........
.bad..........
ca............
.d............
'''),
    ('锤子', 'hammer', '锤头', 'head', '握柄', 'grip', '''
.......33.....
......3223....
.....322123...
....32211123..
...3221111123.
....2111111142
.....41111114.
......441114..
.....bad.44...
....bad.......
...bad........
..bad.........
.cad..........
.ba...........
'''),
    ('法杖', 'magic staff', '顶端宝石', 'crystal', '杖身', 'shaft', '''
..........33..
.........3221.
........321114
......c..2114.
......b...14.a
......bb....ba
.......cbbbaa.
......bad.....
.....bad......
....bad.......
...bad........
..bad.........
.bad..........
ba............
'''),
    ('圆盾', 'round shield', '盾面', 'face', '包边', 'rim', '''
....cbbbba....
..ccb2221baa..
.bb32222111aa.
.b2222121111a.
cb2212121114ad
b22211111144ad
b22111111414ad
b21111114144ad
b11111141444ad
a11111414444ad
.a111414444ad.
.aa1444444add.
..aab444aadd..
....addddd....
'''),
    ('戒指', 'ring', '宝石', 'gem', '指环', 'band', '''
....33332....
...3222221...
..322311114..
..214111114..
...4141144...
.cb.44444.ba.
cbba.....aabd
bbd.......aad
bad.......bad
baa.......bad
.aba.....bad.
..abbbbbbad..
...aadddda...
'''),
    ('吊坠', 'pendant', '水晶', 'crystal', '挂链', 'chain', '''
.c.........b.
.ba.......ba.
..bb.....ba..
...ba...ba...
....cbbba....
.....bad.....
....33321....
...3222114...
..322321114..
..221111114..
...2111114...
....41114....
.....414.....
......4......
'''),
    ('魔法书', 'spellbook', '封面', 'cover', '书脊', 'spine', '''
....33333332..
...c222222211.
..cb2111111114
.cba1111411114
cba11114141114
bb111141114114
ba111114141114
ba111111411114
ba111111111114
ba111111111144
ba4444444444..
bacbbbbbbbb...
.adddddddd....
'''),
    ('钥匙', 'key', '钥匙环', 'bow', '钥匙杆', 'shaft', '''
.........332..
........32211.
.......32..114
.......21...14
.......11...14
.......41..114
......ba41144.
.....bad.444..
....bad.......
...bada.......
..bad.aa......
.cad...d......
.baad.........
...ad.........
'''),
    ('匕首', 'dagger', '刀刃', 'blade', '刀柄', 'grip', '''
..........3332
.........3221.
........3221..
.......32114..
......32114...
.....321114...
....c21114....
....bb114.....
....cba4......
...badba......
..bad..aa.....
.cad....d.....
.baa..........
..d...........
'''),
    ('镐', 'pickaxe', '镐头', 'head', '镐柄', 'handle', '''
.......c......
..3333.ba.....
.222222bba....
....2111111...
......411112..
.......ba4112.
......bad.411.
.....bad...412
....bad.....41
...bad.......4
..bad.........
.bad..........
ca............
.d............
'''),
    ('宝箱', 'treasure chest', '箱体', 'body', '金属包角', 'corner bands', '''
..3333333333..
.c2222222222b.
cb2111111111ba
bb2222222222aa
ba1111111111ad
ba4444bb4444ad
bb2222cb2222aa
ba1111aa1111ad
ba2111111111ad
ba1111111111ad
ba1111111111ad
ba4444444444ad
aa..........dd
'''),
]


def draw(stencil, a, b):
    rows = stencil.strip().splitlines()
    w, h = max(map(len, rows)), len(rows)
    if not 1 <= w <= 14 or not 1 <= h <= 14 or any(len(row) != w for row in rows):
        raise ValueError(f'Malformed stencil: {[len(row) for row in rows]}')
    palette = dict(zip('1234abcd', (RAMPS[a][-1] + ' ' + RAMPS[b][-1]).split()))
    rgba = np.zeros((16, 16, 4), np.uint8)
    for y, row in enumerate(rows, (16-h)//2):
        for x, c in enumerate(row, (16-w)//2):
            if c != '.':
                rgba[y, x] = (*bytes.fromhex(palette[c]), 255)
    solid = rgba[..., 3] > 0
    ink = np.logical_or.reduce([np.roll(solid, d, axis=ax) for ax in [0, 1] for d in [-1, 1]])
    rgba[ink & ~solid] = (25, 20, 36, 255)
    return rgba


def descriptions(drawing, a, b, holdout):
    zh, en, p, pe, q, qe, _ = drawing
    c, ce, mat, me, _ = RAMPS[a]
    d, de, mat2, me2, _ = RAMPS[b]
    if holdout:
        return [f'一件{zh}，{q}为{d}色，{p}为{c}色', f'{en} with {de} {qe} and {ce} {pe}',
                f'{mat2}{q}配{mat}{p}的{zh}', f'{en}, {qe} of {me2}, {pe} of {me}', zh]
    return [f'{zh}，{c}色{p}，{d}色{q}', f'{en} with {ce} {pe} and {de} {qe}',
            f'{zh}的{q}由{mat2}制成，{p}是{mat}', f'{en}, {me} {pe}, {me2} {qe}',
            f'{c}色{p}搭配{d}色{q}的{zh}']


def make_pairs():
    images, indices, holdout = [], [], []
    ids = {'': 0}
    # Reserve pairs of colors across ALL objects; both orientations stay in the same split.
    for a, b in itertools.combinations(range(len(RAMPS)), 2):
        test = a % 2 == 0 and b == a + 1
        for obj in DRAWINGS:
            for i, j in ((a, b), (b, a)):
                images.append(draw(obj[-1], i, j))
                holdout.append(test)
                phrases = descriptions(obj, i, j, test)
                indices.append([ids.setdefault(s, len(ids)) for s in phrases])
    return dict(images=np.stack(images), holdout=np.array(holdout), indices=np.array(indices, np.int64),
                swap=np.arange(len(images), dtype=np.int64) ^ 1, captions=np.array(list(ids)))


def prepare(folder, encoder):
    data = make_pairs()
    preview = Image.new('RGBA', (16*6, 16*4))
    for i, rgba in enumerate(data['images'][:24]):
        preview.paste(Image.fromarray(rgba), ((i%6)*16, (i//6)*16))
    preview.resize((1152, 768), Image.Resampling.NEAREST).save(folder / 'targets.png')
    print('Pairs:', len(data['swap'])//2, 'held-out images:', data['holdout'].sum(),
          'unique prompts:', len(data['captions']), flush=True)
    ctx, mask = encoder(data['captions'].tolist())
    if not np.isfinite(ctx).all() or not mask.any(axis=1).all():
        raise ValueError('Bad text features')
    np.savez(folder / 'pairs.npz', **data, ctx=ctx.astype(np.float16), mask=mask)
    print('Training input ready:', folder / 'pairs.npz', flush=True)
