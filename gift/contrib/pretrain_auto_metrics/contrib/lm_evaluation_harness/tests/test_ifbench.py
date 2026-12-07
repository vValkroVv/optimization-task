from lm_eval.tasks.ifbench import instructions


def _wordpunct_tokenize(text: str):
    return instructions.nltk.tokenize.wordpunct_tokenize(text)


def test_ngram_overlap_uses_word_trigrams(monkeypatch):
    monkeypatch.setattr(instructions.nltk, "word_tokenize", _wordpunct_tokenize)
    checker = instructions.NGramOverlapChecker("ratio:overlap")
    checker.build_description(
        reference_text="""Write a descriptive, fictional, imaginative screenplay of a WW1 veteran with dementia having this experience:

It is 1953. You make an attempt to remember things from the Great War, but remember almost nothing. You remember looking to your side, and seeing a man get shot in the head, and his brains fall out from the back of his head.""",
        percentage=59,
    )
    response = """INT. 1953 BEDROOM DAY
A grey room. Rain taps the window. OLD VETERAN, thin, haunted, sits in a chair. He tries to remember. It is 1953. You make an attempt to remember things from the Great War, but remember almost nothing. You remember looking to your side, and seeing a man get shot in the head, and his brains fall out from the back of his head. The room returns, very silent now."""

    assert not checker.check_following(response)


def test_keyword_position_ignores_standalone_punctuation(monkeypatch):
    monkeypatch.setattr(
        instructions.instructions_util.nltk, "word_tokenize", _wordpunct_tokenize
    )
    monkeypatch.setattr(
        instructions.instructions_util,
        "split_into_sentences",
        lambda _: ["one, two, three giggle."],
    )
    checker = instructions.KeywordSpecificPositionChecker(
        "words:keywords_specific_position"
    )
    checker.build_description(keyword="giggle", n=1, m=4)

    assert checker.check_following("ignored")


def test_words_position_ignores_standalone_punctuation(monkeypatch):
    monkeypatch.setattr(
        instructions.instructions_util.nltk, "word_tokenize", _wordpunct_tokenize
    )
    checker = instructions.WordsPositionChecker("words:words_position")
    checker.build_description(keyword="vibrant")

    assert checker.check_following("First vibrant invention, vibrant now.")


def test_repeat_span_has_inclusive_word_boundaries():
    checker = instructions.RepeatSpanChecker("repeat:repeat_span")
    checker.build_description(
        prompt_to_repeat="how to find what value in a quadratic function lands on a certain point.",
        n_start=10,
        n_end=12,
    )

    assert checker.check_following("on a certain")


def test_repeat_span_preserves_zero_start():
    checker = instructions.RepeatSpanChecker("repeat:repeat_span")
    checker.build_description(
        prompt_to_repeat="The walls are solid but the stones are cracked and cold.",
        n_start=0,
        n_end=7,
    )

    assert checker.get_instruction_args()["n_start"] == 0
    assert checker.check_following("The walls are solid but the stones are")


def test_character_count_requires_words_to_be_unique(monkeypatch):
    checker = instructions.CharacterCountUniqueWordsChecker(
        "ratio:sentence_words"
    )
    monkeypatch.setattr(
        instructions.instructions_util,
        "split_into_sentences",
        lambda _: ["One one.", "One one.", "One one."],
    )

    assert not checker.check_following("ignored")


def test_keywords_multiple_counts_whole_words_only():
    checker = instructions.KeywordsMultipleChecker("count:keywords_multiple")
    checker.build_description(
        keyword1="door",
        keyword2="bread",
        keyword3="cat",
        keyword4="river",
        keyword5="tree",
    )
    response = " ".join(
        [
            "doorway",
            *("bread" for _ in range(2)),
            *("cat" for _ in range(3)),
            *("river" for _ in range(5)),
            *("tree" for _ in range(7)),
        ]
    )

    assert not checker.check_following(response)


def test_pronoun_count_includes_demonstrative_and_indefinite_pronouns(
    monkeypatch,
):
    monkeypatch.setattr(instructions.nltk, "word_tokenize", _wordpunct_tokenize)
    checker = instructions.PronounCountChecker("count:pronouns")
    checker.build_description(N=3)

    assert checker.check_following("This and that help someone.")


def test_sentence_alphabet_ignores_leading_punctuation(monkeypatch):
    sentences = [
        f"{letter.upper()} word." for letter in "abcdefghijklmnopqrstuvwxyz"
    ]
    sentences[0] = f'"{sentences[0]}'
    monkeypatch.setattr(
        instructions.instructions_util,
        "split_into_sentences",
        lambda _: sentences,
    )
    checker = instructions.SentenceAlphabetChecker("custom:sentence_alphabet")

    assert checker.check_following("ignored")
