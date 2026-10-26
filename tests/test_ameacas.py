import pytest

from detect_ofense.inference.ameacas import e_ameaca

AMEACAS = ["vou te matar", "vou matar você", "vou matar vocês todos", "vou te pegar e te quebrar a cara", "vai levar um tiro",
           "te mato amanhã", "ele merece morrer", "tomara que você morra", "vai se matar", "vamos matar todos eles", "vou matar o professor"]
FIGURADOS = ["vou te matar de rir", "vou te matar de inveja com essa viagem", "vocês vão morrer de infarto", "ele se mata de estudar",
             "meu pai vai me matar se eu reprovar", "vou matar aula", "vou matar a saudade", "estou morrendo de saudade"]


@pytest.mark.parametrize("t", AMEACAS)
def test_ameaca_detectada(t):
    assert e_ameaca(t)


@pytest.mark.parametrize("t", FIGURADOS)
def test_uso_figurado_nao_e_ameaca(t):
    assert not e_ameaca(t)
