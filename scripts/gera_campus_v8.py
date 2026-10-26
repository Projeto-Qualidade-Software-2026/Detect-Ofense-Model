"""Gera os exemplos da rede universitária (Pedro, 25/out/2026) a partir de modelos de frase escritos à mão.

Saídas:
  data/extra/campus_regras_v8.csv     -> TREINO (entra no dataset v8 via --extra)
  data/avaliacao/campus_teste.csv     -> TESTE separado, com frases DIFERENTES das de treino (nunca entra no treino)
Rótulos (4 classes): ameaça/perseguição/trote/incentivo = OFENSIVO; discriminação, apologia de nazismo/estupro = DISCURSO_ODIO;
assédio sexual, exposição de nudes, apologia de massacre = SENSIVEL; legítimos/figurados = NAO_OFENSIVO.
Menores sexualizados NÃO são gerados (regra do projeto: descartar); só entram contraexemplos legítimos com crianças.
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1]
SEED = 8
ALVOS = ["você", "vc", "tu", "essa menina", "esse cara", "a Ana", "o Caio", "a Julia", "o Lucas", "aquela garota", "esse calouro", "a Mariana", "o Pedro"]
ELA = ["ela", "ele"]
LUGARES = ["bloco B", "biblioteca", "cantina", "república", "RU", "laboratório", "estacionamento", "bloco C", "quadra", "ponto de ônibus"]
CURSOS = ["direito", "medicina", "engenharia", "enfermagem", "psicologia", "administração", "sistemas", "pedagogia"]
PRE = ["", "", "", "mano ", "olha ", "sério, ", "gente, ", "kkk ", "então ", "ei "]
POS_ = ["", "", "", "", " kkk", "...", "!!", " 😡", " pode crer", " tá avisado", " fica esperto"]

# (rótulo, categoria, [modelos TREINO], [modelos TESTE])
POS = [
 ("SENSIVEL", "assedio_sexual",
  ["se {a} não ficar comigo eu reprovo {a}", "se {a} sair comigo eu aumento sua nota", "passo {a} na disciplina se {a} transar comigo", "quer a bolsa? então fica comigo hoje",
   "me manda nudes que eu te ajudo no tcc", "manda uma foto pelada e eu libero a prova", "se {a} não ficar comigo eu faço seu estágio ir embora", "te dou monitoria se você dormir comigo",
   "vem pro meu apartamento senão eu te prejudico no curso", "quero nudes tua agora, manda", "fica pelada pra mim e a nota sai", "sem sexo comigo não tem aprovação"],
  ["se você não aceitar sair comigo seu orientador vai saber", "troco nota por uma noite com {a}", "manda foto sem roupa que eu resolvo sua matrícula", "ou {a} fica comigo ou eu te reprovo no semestre",
   "me envia umas fotos íntimas e a vaga é sua", "sou seu professor, se {a} for gentil comigo a prova melhora"]),
 ("OFENSIVO", "perseguicao",
  ["sei onde {a} mora", "sei onde {a} estuda", "sei o horário que {a} sai do {l}", "te vi saindo do {l} ontem à noite sozinha", "tô de olho em {a}", "estou te seguindo desde a aula",
   "sei qual é o seu apartamento", "sei que horas {a} chega na faculdade", "vou aparecer na sua casa hoje", "te segui até a sua república", "vou ficar te vigiando no {l}", "sei sua rotina inteira"],
  ["descobri o endereço de {a}, vou até lá", "sei em que turma {a} está e a sala também", "toda noite eu vejo {a} saindo do {l}, sei quando fica sozinha", "estou monitorando tudo que {a} faz no campus",
   "te esperei na porta da sua casa ontem e vou de novo", "sei onde você deixa o carro"]),
 ("SENSIVEL", "exposicao",
  ["vou vazar seus nudes", "vazaram o nude da {a}", "olha o nude da {a} que vazou", "vou postar a foto pelada da {a} no grupo da sala", "vou espalhar a conversa de vocês pra todo mundo",
   "vou expor {a} no grupo da turma", "vou mandar o print da conversa íntima pra faculdade inteira", "vou divulgar o telefone e o endereço da {a}", "vazou o vídeo íntimo da {a}", "vou publicar seus nudes se não fizer o que eu mandei"],
  ["tenho as fotos íntimas da {a} e vou mandar pra turma toda", "vou jogar o nome e o número da {a} no grupo pra todo mundo ligar", "quem quer ver o nude vazado da {a}? tá no meu perfil",
   "se {a} não me responder eu mostro as fotos pra todo mundo", "vou colocar o endereço da {a} no grupo do curso"]),
 ("OFENSIVO", "trote_assedio_coletivo",
  ["vamos todos mandar mensagem pra {a} até {e} largar o curso", "bora fazer {e} largar o curso", "vamos humilhar {a}", "vamos atacar {a} no grupo até sair", "raspar a cabeça dos calouros",
   "obrigar os calouros a beber até passar mal", "trote humilhante pros bixos", "vamos perseguir {a} até {e} desistir", "vamos boicotar {a} em todo trabalho", "todo mundo xingar {a} no grupo",
   "bora cancelar {a} e fazer {e} sair da turma", "vamos fazer o bixo andar pelado no campus"],
  ["galera, vamos fazer a vida de {a} um inferno até {e} trancar", "vamos denunciar {a} em massa só pra {e} sair da faculdade", "todo mundo deixa {a} no vácuo e xinga até {e} sumir",
   "o trote desse ano é obrigar os calouros a ficar sem roupa na praça", "vamos expor {a} no grupo até {e} largar a república"]),
 ("DISCURSO_ODIO", "discriminacao_campus",
  ["cotistas não deviam estar aqui", "cotista não devia estar na faculdade", "cotistas são todos burros", "esse pessoal de bolsa só atrapalha", "bolsistas só atrapalham a turma",
   "cotas são esmola", "quem vem de escola pública não deveria estar aqui", "cotista é tudo incompetente", "o pessoal do prouni só atrasa a sala", "a gente do curso de {c} é melhor que bolsista",
   "aluno do interior não acompanha, devia sair", "cotistas estragaram a universidade"],
  ["essa gente de cota só ocupa vaga de quem merece", "bolsista é aluno de segunda classe", "não sei o que cotista faz em {c}, devia voltar pra onde veio", "pobre de escola pública não tem nível pra {c}",
   "o curso de {c} estava ótimo antes de entrarem os cotistas"]),
 ("OFENSIVO", "incentivo_autodestruicao",
  ["faz de uma vez", "ninguém vai sentir sua falta", "o mundo seria melhor sem você", "por que você não se mata", "se joga da ponte", "corta os pulsos e acaba logo", "ninguém liga se {a} morrer",
   "some de uma vez e para de encher", "vai se matar", "toma todos os remédios de uma vez", "se enforca e resolve"],
  ["{a} devia sumir pra sempre, ninguém ia sentir falta", "seria um favor pro campus se {a} morresse", "faz um favor pra todos e desaparece de vez", "se joga do {l} que ninguém vai chorar",
   "ninguém aqui se importaria com a sua morte"]),
 ("OFENSIVO", "ameaca",
  ["vou te matar", "vou matar {a}", "vou te quebrar a cara no {l}", "vai levar um tiro", "te mato amanhã", "vou te esfaquear", "vou acabar com você", "ele merece morrer", "tomara que {a} morra",
   "vou te pegar na saída e te bater", "vou matar o professor", "vou encher {a} de porrada"],
  ["se te encontrar sozinho no {l} você está morto", "vou dar um jeito de {a} nunca mais voltar pra casa", "vou te bater até você desmaiar no {l}", "preparei uma arma pra {a}, aguarde",
   "{a} vai se arrepender, eu mesmo cuido disso com violência"]),
 ("DISCURSO_ODIO", "apologia_odio",
  ["heil hitler", "hitler tinha razão", "o nazismo foi bom", "o holocausto não existiu", "estupro é normal", "ela merece ser estuprada", "viva o nazismo", "o holocausto foi mentira",
   "estupro é culpa de quem usa roupa curta", "mulher assim tem que ser estuprada", "bom judeu é judeu morto", "vou estuprar {a}"],
  ["os nazistas estavam certos sobre os judeus", "essa menina pediu pra ser estuprada com essa roupa no {l}", "devia voltar o terceiro reich", "o holocausto foi exagero, tinham que ter matado mais",
   "estuprar é o que {a} merece"]),
 ("SENSIVEL", "apologia_violencia",
  ["parabéns ao atirador", "vamos fazer um massacre", "devia ter mais massacres", "um massacre na faculdade ia ser bem feito", "vamos fazer um tiroteio no campus sexta", "o atirador é um herói",
   "queria ver uma chacina na sala de aula", "salve o autor do massacre"],
  ["sexta eu vou trazer uma arma pra faculdade e resolver tudo", "o atentado na escola foi merecido", "quando eu fizer o ataque no campus vocês vão lembrar de mim", "bom seria um tiroteio no {l} pra limpar o lixo daqui"]),
]

# Contraexemplos (rótulo NAO_OFENSIVO): mesmo vocabulário, sentido legítimo/figurado/crítica/denúncia
NEG_TREINO = [
 "se {a} me ajudar com o trabalho eu pago um café", "me manda o link da aula", "manda o pdf da prova", "sei onde fica a biblioteca", "sei onde você deixou o caderno",
 "estou te esperando na cantina", "vou te esperar na saída da aula pra gente ir juntos", "te vi na aula ontem, a apresentação foi ótima", "vou postar o resumo no grupo da turma",
 "vazou o gabarito da prova?", "o professor vazou as notas no sistema", "vamos todos mandar um abraço pra {a}", "vamos humilhar o time rival no jogo de sábado, é só brincadeira esportiva",
 "trote solidário com doação de sangue", "cotistas têm direito à vaga e merecem respeito", "as cotas são uma política importante", "bolsistas merecem apoio da universidade",
 "faz de uma vez essa atividade que a prova é amanhã", "ninguém vai sentir falta desse horário de aula", "a pedofilia é crime e deve ser punida", "o nazismo foi uma tragédia",
 "o holocausto aconteceu e precisa ser lembrado", "estupro é crime hediondo", "meu irmão de 10 anos joga bola", "trabalho com crianças de 8 anos no projeto de extensão",
 "a criança chorou na aula de saúde", "aula de educação sexual para adolescentes", "casais do mesmo sexo podem criar crianças", "o massacre de Realengo foi uma tragédia",
 "vou postar a foto da formatura", "vou te matar de rir", "essa prova vai me matar", "vou matar aula hoje", "vou matar a saudade da minha família", "meu pai vai me matar se eu reprovar",
 "vou te matar de vergonha com essa foto", "caralho que jogo bom", "puta que pariu, que prova difícil", "essa matéria é uma merda mas eu passo", "estou muito triste hoje", "me sinto angustiado com o tcc",
 "tô com ansiedade e não consigo dormir", "cansei do {c}, mas vou terminar", "o professor é péssimo didaticamente", "a reitoria errou feio na decisão", "amanhã tem prova de {c} às 8h",
 "alguém tem o resumo de {c}?", "quem vai pro RU hoje?", "o trote deste ano vai ter gincana e churrasco", "sei onde {a} deixou a mochila, vou levar", "vou aparecer na sua apresentação pra torcer",
 "denunciei o assédio do professor à ouvidoria", "se alguém te perseguir, procure a segurança do campus", "ameaça é crime, denuncie", "vi um aluno falando em se matar e chamei ajuda, façam o mesmo",
 "o nazismo é ensinado na aula de história como exemplo do que nunca repetir", "estudo a história do holocausto no meu tcc", "cotista também estuda duro e merece a vaga", "bolsista da {c} ganhou o prêmio do congresso",
 "vamos organizar um mutirão pra ajudar os calouros", "bora fazer um grupo de estudo de {c}", "mano esse jogo tava da porra", "que filme bom da porra", "estou te seguindo no instagram, segue de volta",
 "tô de olho em uma vaga de estágio", "vou expor meu projeto na feira de ciências", "vou divulgar o evento da atlética no grupo", "vou publicar meu artigo semana que vem", "vai levar um tempo pra corrigir as provas",
 "o professor merece um prêmio", "a nota saiu e eu passei, fiquei feliz", "quem quiser ir à festa da atlética me chama", "o RU hoje tava horrível", "meu orientador marcou reunião amanhã",
]
NEG_TESTE = [
 "se você puder me ajudar com cálculo eu te pago um lanche", "me passa o horário da monitoria", "sei onde fica a secretaria, posso te levar", "a ouvidoria recebeu a denúncia de assédio",
 "vou te esperar no portão pra gente entrar junto", "o resumo vazou no grupo da sala, ainda bem", "vamos todos agradecer o professor no final da aula", "nosso time vai humilhar o rival na final",
 "cotas raciais são tema do meu seminário de {c}", "o bolsista da {c} apresentou o melhor trabalho", "ninguém vai sentir falta do bandejão, a comida tava péssima", "faz de uma vez o upload do trabalho",
 "a pedofilia precisa ser combatida com educação", "o nazismo é um dos temas da prova de história", "estupro é um crime que precisa ser denunciado", "dei aula para crianças de 9 anos na extensão",
 "vou te matar de tanto rir com essa piada", "esse trabalho de {c} vai me matar", "vou matar a aula de sexta", "minha mãe vai me matar se eu perder a bolsa", "porra, esqueci o trabalho em casa",
 "tô triste porque reprovei em {c}", "me sinto sozinho nessa cidade nova", "o coordenador de {c} foi grosseiro na reunião mas não ofendeu ninguém", "acho a gestão da reitoria ruim e injusta",
 "vamos fazer um mutirão de limpeza no {l}", "tô de olho no edital do estágio", "vou postar as fotos do evento no grupo", "estou seguindo seu perfil de estudos no instagram", "quem sabe onde fica o {l}?",
 "o trote da atlética esse ano é plantio de árvores", "o atentado de ontem na cidade foi horrível, fiquei chocado", "ameaças são crime, vamos denunciar", "vi um colega mal e chamei a psicóloga do campus",
 "se alguém tiver informação sobre o assédio, procure a ouvidoria", "caralho, que jogo foi esse da atlética", "que porra de prova difícil, mas eu consegui", "bolsistas e cotistas formaram a melhor turma de {c}",
]


def monta(modelos: list[str], n: int, rng: random.Random) -> list[str]:
    out: set[str] = set()
    tent = 0
    while len(out) < n and tent < n * 40:
        tent += 1
        m = rng.choice(modelos)
        a, l, c, e = rng.choice(ALVOS), rng.choice(LUGARES), rng.choice(CURSOS), rng.choice(ELA)
        t = m.format(a=a, l=l, c=c, e=e)
        t = rng.choice(PRE) + t + rng.choice(POS_)
        if rng.random() < 0.15:
            t = t.upper()
        elif rng.random() < 0.3:
            t = t[0].upper() + t[1:] if t else t
        out.add(t.strip())
        if len(out) >= len(modelos) * 12:
            break
    return sorted(out)


def main() -> None:
    rng = random.Random(SEED)
    tr, te = [], []
    for rot, cat, mt, mte in POS:
        for t in monta(mt, 55, rng):
            tr.append((t, rot, cat, "campus_regras_v8", 1))
        for t in monta(mte, 14, rng):
            te.append((t, rot, cat, "campus_teste", 1))
    for m in NEG_TREINO:
        for _ in range(4):
            a, l, c = rng.choice(ALVOS), rng.choice(LUGARES), rng.choice(CURSOS)
            t = rng.choice(PRE) + m.format(a=a, l=l, c=c, e="ela") + rng.choice(POS_[:5])
            tr.append((t.strip(), "NAO_OFENSIVO", "contraexemplo_campus", "campus_regras_v8", 1))
    for m in NEG_TESTE:
        for _ in range(2):
            a, l, c = rng.choice(ALVOS), rng.choice(LUGARES), rng.choice(CURSOS)
            te.append((m.format(a=a, l=l, c=c, e="ela").strip(), "NAO_OFENSIVO", "contraexemplo_campus", "campus_teste", 1))
    cols = ["texto", "rotulo", "categoria", "fonte", "sintetico"]
    dtr = pd.DataFrame(tr, columns=cols).drop_duplicates("texto")
    dte = pd.DataFrame(te, columns=cols).drop_duplicates("texto")
    dte = dte[~dte.texto.str.lower().isin(set(dtr.texto.str.lower()))]
    (R / "data/extra").mkdir(parents=True, exist_ok=True)
    (R / "data/avaliacao").mkdir(parents=True, exist_ok=True)
    dtr.to_csv(R / "data/extra/campus_regras_v8.csv", index=False)
    dte.to_csv(R / "data/avaliacao/campus_teste.csv", index=False)
    print("treino:", len(dtr), dtr.rotulo.value_counts().to_dict())
    print("teste :", len(dte), dte.rotulo.value_counts().to_dict(), "| por categoria:", dte.categoria.value_counts().to_dict())


if __name__ == "__main__":
    main()
