from gomoku.protocol import decode, encode, hello, move, welcome


def test_encode_decode_roundtrip():
    for msg in [hello("A"), move(3, 4), welcome("p1")]:
        data = encode(msg)
        assert data.endswith(b"\n")
        assert decode(data) == msg


def test_decode_rejects_non_object():
    import pytest
    with pytest.raises(ValueError):
        decode(b"[1,2,3]")


def test_decode_rejects_missing_type():
    import pytest
    with pytest.raises(ValueError):
        decode(b'{"x": 1}')
