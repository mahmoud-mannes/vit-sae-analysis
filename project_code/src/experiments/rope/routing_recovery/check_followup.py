"""CPU identities for the three follow-up experiments. No downloads."""

from types import SimpleNamespace

import torch

import gate
import intact_bias
import intervene
import localize
import offset
import partition
import scale_bias


def check_partitions(q, k, v, r, a):
    args = (a, q, k, v, r, "row", 0)
    near = partition.region("r2")
    random = partition.region("random")
    assert torch.equal(near.sum(1), random.sum(1))
    assert random.diagonal().all()
    for mode, code in (("keep_czm", 7), ("keep_cz", 0)):
        ref = intervene.components(*args, mode, None)[0]
        for mask in (near, random):
            got = partition.partitioned(*args, "partition", None, near=mask, code=code)[
                0
            ]
            torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)
    clean, off = torch.randn(2, 3, 196, 196).unbind()
    for code in range(8):
        p = partition.combine(clean, off, near, code)
        assert (p >= -1e-7).all()
        torch.testing.assert_close(p.sum(-1), torch.ones_like(p[..., 0]))
        expected_mass = ((clean if code & 1 else off).softmax(-1) * near).sum(-1)
        torch.testing.assert_close((p * near).sum(-1), expected_mass)
        for bit, mask in [(2, near), (4, ~near)]:
            expected = (
                (clean if code & bit else off)
                .masked_fill(~mask, -torch.inf)
                .softmax(-1)
            )
            conditional = (p * mask) / (p * mask).sum(-1, keepdim=True)
            torch.testing.assert_close(conditional, expected, rtol=1e-5, atol=1e-6)


def check_offsets(q, k, v, r, a):
    mask = intervene.parameters(r, "row", 1)[1]
    qb = q[:, :, 1:].mean((0, 2), keepdim=True) * a.scale
    kb = k[:, :, 1:].mean((0, 2), keepdim=True)
    prior = offset.delta(qb, kb, r, mask)
    controls, kernel, err = offset.offset_controls(prior)
    assert kernel.shape[-1] == 27 and err < 1e-4
    torch.testing.assert_close(controls["even"] + controls["odd"], prior)
    torch.testing.assert_close(controls["even"], controls["even"].transpose(-1, -2))
    torch.testing.assert_close(controls["odd"], -controls["odd"].transpose(-1, -2))
    table = {id(a): (qb, kb, prior, controls, mask)}
    args = (a, q, k, v, r, "row", 0)
    for mode, code in (("keep_czm", 15), ("keep_cz", 0)):
        ref = intervene.components(*args, mode, None)[0]
        got = offset.terms(*args, "offset", None, table=table, code=code)[0]
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)

    fields = gate.templates(kernel[0])
    torch.testing.assert_close(fields["fixed"], prior, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        fields["mirror"], prior.transpose(-1, -2), rtol=1e-5, atol=1e-6
    )
    frame = fields["fixed"].logsumexp(-1, keepdim=True)
    torch.testing.assert_close(
        fields["frame"], frame - frame.mean(-2, keepdim=True), rtol=1e-5, atol=1e-6
    )
    for i in range(3):
        a1, a2 = fields["fixed"], fields[f"scramble_{i}"]
        assert not torch.equal(a1, a2)
        assert torch.equal(a1.diagonal(dim1=-2, dim2=-1), a2.diagonal(dim1=-2, dim2=-1))
        assert torch.equal(a1.flatten(-2).sort().values, a2.flatten(-2).sort().values)
    got = gate.modified(*args, "fixed_cz", None, fields={id(a): fields})[0]
    ref = offset.terms(*args, "offset", None, table=table, code=1)[0]
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)
    # The fixed correction changes only conditional mixing. The frame edit
    # changes only the gate. Encode CLS mass in one value channel to check both.
    values = v.clone()
    values[..., 0] = 0
    values[:, :, 0, 0] = 1
    tagged = (a, q, k, values, r, "row", 0)
    off = intervene.components(*tagged, "keep_none", None)[0]
    fixed = gate.modified(*tagged, "fixed", None, fields={id(a): fields})[0]
    for side in (14, 20, 28):
        rows = torch.arange(side * side) // side
        disp = rows[:, None] - rows
        # Construct a synthetic extension of the original relative table.
        new_prior = kernel[..., disp.clamp(-13, 13) + 13]
        transferred, _ = scale_bias.tables(new_prior, kernel, side)
        torch.testing.assert_close(transferred["fixed"], new_prior)
        torch.testing.assert_close(transferred["mirror"], new_prior.transpose(-1, -2))
        torch.testing.assert_close(transferred["scaled"][..., -1, 0], kernel[..., -1])
        if side == 14:
            torch.testing.assert_close(transferred["fixed"], transferred["scaled"])
            result = scale_bias.mix(
                *tagged, "fixed", None, fields={id(a): transferred}
            )[0]
            torch.testing.assert_close(result, fixed)
    framed = gate.modified(*tagged, "frame", None, fields={id(a): fields})[0]
    torch.testing.assert_close(fixed[..., 0], off[..., 0])
    expected = (off[..., 0].logit() - fields["frame"].squeeze(-1)).sigmoid()
    torch.testing.assert_close(framed[..., 0], expected)

    def content(y):
        return (y[..., 1:] - y[..., :1] * values[:, :, :1, 1:]) / (1 - y[..., :1])

    torch.testing.assert_close(content(framed), content(off))
    assert not torch.allclose(content(fixed), content(off))
    original = intervene.components(*tagged, "keep_czm", None)[0]
    shifts = {id(a): fields["fixed"]}
    for sign in (-1, 0, 1):
        trial = intact_bias.correct(*tagged, sign, None, shifts=shifts)[0]
        torch.testing.assert_close(trial[..., 0], original[..., 0])
        if sign == 0:
            torch.testing.assert_close(trial, original)
        else:
            assert not torch.allclose(content(trial), content(original))


def check_localization():
    x = torch.randn(3, 3, 224, 224)
    canvas, y = localize.tiles(x)
    tiles = canvas.unfold(2, 16, 16).unfold(3, 16, 16)
    patches = tiles.permute(0, 2, 3, 1, 4, 5).reshape(len(x), 4, 196, -1)
    ordered = patches.square().sum(-1).sort(-1).values
    torch.testing.assert_close(ordered, ordered[:, :1].expand_as(ordered))
    for i, (row, col) in enumerate(localize.POSITIONS):
        crop = canvas[i::4, :, row * 16 : row * 16 + 128, col * 16 : col * 16 + 128]
        assert torch.equal(crop, canvas[::4, :, 16:144, 48:176])
    torch.testing.assert_close(y[1] - y[0], torch.tensor([4 / 14, 0.0]))
    torch.testing.assert_close(y[3] - y[2], torch.tensor([0.0, 4 / 14]))
    mask = torch.full((3, 224, 224), 2)
    mask[0, :112, 112:] = 1
    mask[1, 112:, :112] = 1
    xy, valid = localize.centroid(mask)
    assert valid.tolist() == [True, True, False]
    torch.testing.assert_close(xy[:2], torch.tensor([[0.25, 0.75], [0.75, 0.25]]))


if __name__ == "__main__":
    torch.manual_seed(41)
    torch.set_num_threads(2)
    idx = torch.arange(196)
    angle = torch.stack((idx // 14, idx % 14), dim=1).repeat_interleave(32, dim=1) * 0.2
    rope = torch.cat((angle.sin(), angle.cos()), 1)
    attn = SimpleNamespace(scale=64**-0.5)
    query, key, value = torch.randn(3, 4, 3, 197, 64).unbind()
    check_partitions(query, key, value, rope, attn)
    check_offsets(query, key, value, rope, attn)
    check_localization()
    print(
        "Routing partitions, fixed biases, gate, scale and localization checks passed."
    )
