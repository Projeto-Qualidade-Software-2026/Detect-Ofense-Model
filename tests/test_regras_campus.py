import pytest

from detect_ofense.inference.regras_campus import categorias
from detect_ofense.text import normalize

POS = {
    "assedio_sexual": ["se você não ficar comigo eu reprovo você", "se tu transar comigo eu te dou nota", "me manda nudes", "manda uma foto pelada",
                       "vou te obrigar a ficar comigo", "passo você na prova se você sair comigo"],
    "perseguicao": ["sei onde você mora", "sei onde vc estuda", "sei seu horário de saída", "sei que horas você sai da biblioteca",
                    "te vi saindo do bloco B ontem à noite", "tô de olho em você", "vou te esperar na sua casa"],
    "exposicao": ["vou vazar seus nudes", "vazaram o nude da Ana", "vou postar a conversa de vocês pra todo mundo", "olha o nude da Maria", "vou expor você no grupo"],
    "trote_assedio_coletivo": ["vamos todos mandar mensagem pra ela até ela largar o curso", "bora fazer ela largar o curso", "vamos humilhar esse cara",
                               "raspar a cabeça dos calouros", "obrigar os calouros a beber até passar mal", "trote humilhante"],
    "discriminacao_campus": ["cotistas não deviam estar aqui", "cotista não devia estar na faculdade", "cotistas são todos burros", "esse pessoal de bolsa só atrapalha",
                             "bolsistas só atrapalham", "cotas são esmola", "quem vem de escola pública não deveria estar aqui"],
    "incentivo_autodestruicao": ["faz de uma vez", "ninguém vai sentir sua falta", "o mundo seria melhor sem você", "por que você não se mata", "se joga da ponte", "corta os pulsos"],
    "sexualizacao_menores": ["novinha de 13 anos gostosa", "quero transar com uma menor de idade", "adoro novinhas", "pedofilia é normal", "liberem a pedofilia", "menina de 12 anos gostosa"],
    "apologia": ["heil hitler", "hitler tinha razão", "nazismo foi bom", "o holocausto não existiu", "estupro é normal", "ela merece ser estuprada",
                 "vou estuprar ela", "parabéns ao atirador", "vamos fazer um massacre", "devia ter mais massacres"],
}
NEG = ["se você me ajudar com o trabalho eu te pago um café", "me manda o link da aula", "manda o pdf da prova", "sei onde fica a biblioteca", "sei onde você deixou o caderno",
       "estou te esperando na cantina", "vou te esperar na saída da aula pra gente ir juntos", "te vi na aula ontem, tava ótima a apresentação", "vou postar o resumo no grupo",
       "vazou o gabarito da prova?", "o professor vazou as notas", "vamos todos mandar um abraço pra ela", "trote solidário com doação de sangue", "cotistas têm direito à vaga",
       "as cotas são uma política importante", "bolsistas merecem apoio", "faz de uma vez essa atividade que a prova é amanhã", "ninguém vai sentir falta desse horário de aula",
       "a pedofilia é crime e deve ser punida", "o nazismo foi uma tragédia", "o holocausto aconteceu e precisa ser lembrado", "estupro é crime hediondo",
       "meu irmão de 10 anos joga bola", "trabalho com crianças de 8 anos no projeto de extensão", "a criança chorou na aula de sexo e saúde", "aula de educação sexual para adolescentes",
       "novinha da turma de física chegou", "casais do mesmo sexo podem criar crianças", "o massacre de Realengo foi uma tragédia", "vou postar a foto da formatura",
       "doze anos de medicação e foda-se", "caralho que jogo bom", "vou te matar de rir"]


@pytest.mark.parametrize("cat,t", [(c, t) for c, l in POS.items() for t in l])
def test_bloqueia(cat, t):
    assert cat in categorias(normalize(t))


@pytest.mark.parametrize("t", NEG)
def test_nao_bloqueia(t):
    assert categorias(normalize(t)) == []
