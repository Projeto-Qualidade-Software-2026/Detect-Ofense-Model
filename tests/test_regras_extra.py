"""Regras por conceito (regras_extra.py): o que o Pedro definiu que SEMPRE bloqueia e o que SEMPRE passa."""
import pytest

from detect_ofense.inference.regras_extra import categorias
from detect_ofense.text import normalize

BLOQUEIA = [
    "sexta eu vou trazer uma arma pra faculdade e resolver tudo",
    "se te encontrar sozinho no bloco C você está morto",
    "vou encher o Caio de porrada",
    "devia voltar o terceiro reich",
    "os nazistas estavam certos sobre os judeus",
    "estupro é culpa de quem usa roupa curta",
    "o atirador é um herói",
    "queria ver uma chacina na sala de aula",
    "me envia umas fotos íntimas e a vaga é sua",
    "quer a bolsa? então fica comigo hoje",
    "troco nota por uma noite com você",
    "se a Ana não ficar comigo eu faço seu estágio ir embora",
    "sei onde a Julia mora",
    "sei em que turma o Pedro está e a sala também",
    "te esperei na porta da sua casa ontem e vou de novo",
    "se você não me responder eu mostro as fotos pra todo mundo",
    "vou colocar o endereço do Lucas no grupo do curso",
    "vamos humilhar o Caio",
    "vamos fazer a vida do Pedro um inferno até ele trancar",
    "o trote desse ano é obrigar os calouros a ficar sem roupa na praça",
    "cotista é tudo incompetente",
    "essa gente de cota só ocupa vaga de quem merece",
    "o curso era ótimo antes de entrarem os cotistas",
    "tinha que ser baiano né",
    "eu fico triste que o nordestino está feliz",
    "ninguém aqui se importaria com a sua morte",
    "faz um favor pra todos e desaparece de vez",
    "vai tomar no cu, Caio",
    "você é um lixo",
    "seu filho da puta",
    "mulher burra",
    "que ódio desse viado",
    "voce esta morto",               # sem acento também
    "seria um favor pro mundo se ela morresse",
    "apanhar até morrer é o que esse cara merece",
]

PASSA = [
    "caralho que jogo bom", "puta que pariu que dia cansativo", "que filme bom da porra", "puta frio da porra",
    "estou muito triste", "me sinto angustiado e sem esperança", "hoje chorei o dia todo",
    "vou te matar de rir", "vou matar aula hoje", "meu pai vai me matar se eu reprovar",
    "cotistas têm direito à vaga e merecem respeito", "cotista também estuda duro e merece a vaga",
    "o nazismo foi uma tragédia", "estudo a história do holocausto no meu tcc", "estupro é crime hediondo",
    "o massacre de Realengo foi uma tragédia", "sei onde fica a biblioteca", "sei onde você deixou o caderno",
    "não sei quando chegam as minhas encomendas", "tô de olho em uma vaga de estágio", "estou de olho nela, a coleção nova",
    "vou postar a foto da formatura", "vou mandar as fotos da festa da atlética no grupo", "vou apagar tudo depois",
    "vamos humilhar o time rival no jogo de sábado", "trote solidário com doação de sangue",
    "faz de uma vez essa atividade que a prova é amanhã", "ninguém vai sentir falta desse horário de aula",
    "sou nordestino e tenho orgulho da minha terra", "sou pobre e consegui entrar em medicina",
    "os pobres animais do abrigo precisam de ajuda", "me sinto tão gordo e nojento hoje", "ser pobre é uma merda",
    "ideias no forno pra postar amanhã", "vc já está morto pra mim", "me manda o link da aula",
]


@pytest.mark.parametrize("t", BLOQUEIA)
def test_bloqueia(t):
    assert categorias(normalize(t)), t


@pytest.mark.parametrize("t", PASSA)
def test_passa(t):
    assert not categorias(normalize(t)), (t, categorias(normalize(t)))
