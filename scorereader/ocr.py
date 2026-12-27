"""Reads the rows of the words of a scan with Tesseract, when it is installed. This is the one step that uses a model.

Tesseract is a small text reader that runs on this computer (Apache-2.0 licence). The reader does not need it: the
notes are read by rules alone, and the words can be read by the letter shapes of the hymn (scorereader.lyrics). Where
Tesseract is installed and asked for, it reads each row of words as one line of text, and this step cuts the line
into the syllables of the row with their places, so that scorereader.lyrics.set_under() can set them under the notes.

The rows are the reader's own (scorereader.words): Tesseract never sees the notes.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import itertools
import os
import re
import shutil
import subprocess
import threading
import unicodedata

import cv2
import numpy as np

from . import scripts, setting

_OCR_CACHE_LOCK = threading.Lock()


def _ocr_workers() -> int:
    """Bounded OCR worker count respecting SCOREREADER_THREADS (1 = exact sequential)."""
    raw = setting('THREADS')
    if raw is not None and str(raw).strip():
        try:
            return max(1, int(str(raw).strip()))
        except ValueError:
            pass
    return min(os.cpu_count() or 4, 8)

PROGRAM = 'tesseract'    # the program's name, or its path (SCOREREADER_TESSERACT names another)
LANGUAGE = 'eng'         # the language file (SCOREREADER_OCR_LANGUAGE names another, as 'eng+ell')
HIGH = 40                # a row of words is scaled so that its band is this many px high
AGAIN = (32, 50)         # a second look: the row is read again at these sizes, and the reading that fits best is kept.
#                          With a list of words that is the reading of which the list holds the most letters, else
#                          the one that Tesseract is surest of. A row whose words the list holds all is not read
#                          again (an empty tuple: each row is read once)
ROOM = (0.6, 2.0)        # the room kept over and under the band, and at its sides, in staff spaces
DIGITS = True            # a 0 or a 1 that Tesseract read in the place of a letter is read as that letter (O, I, l)
DIGIT_JOIN = True        # a 0 with a hyphen beside it is the syllable o too ('The-0-to-kos')
SECTION = 'sg'           # with a list of words, a § beside letters is the first of these letters that makes a word of
#                          the list: Tesseract reads an S or a G that a stem or a slur touches as a § ('1§' is 'is',
#                          '§reat' is 'great', '§+one' is 'stone'). An o was tried third and changed only one misread
#                          into another ('§n' for 'in' became 'on'). None: off.
DIGIT_LIST = True        # with a list of words, a 1 among small letters is an i where the list holds the word with an i
#                          and not with an l ('1s' is 'is'): the word is the piece with the pieces that its hyphens
#                          join it to, with the word that the row before leaves open where the piece stands in the first
#                          word of its row ('Al-le-' and then 'lu-1a' is 'alleluia', see MEND_BEFORE), or the piece alone
#                          where no hyphen stands beside it. False: an l. (The piece stays as sure as Tesseract was of
#                          the digit: counted as a piece that it is not sure of, so that the mending may choose the
#                          letter, short pieces went that had been read right, 2 syllables gained and 4 lost on all
#                          scan pages.)
ROUND = (('Q', 'QO', 'OQ', 'Qo', 'Oo'), '©', 0.7)   # with a list of words that holds the word O: a word that is read
#                          as one of these and stands alone is the word O. And the sign after them is, where it is this
#                          share of the row's height wide or more (a narrow one is a dot or a piece of a note) and no
#                          number follows it (the sign of a copyright line). (None: off)
SURE = (20, True)        # a word that Tesseract is less sure of than this (of 100) and that has under three letters is
#                          left out; with a list of words it stays when the list holds it (True)
SURE_PAIR = True         # and it stays as the list's word one letter away where it has two letters and the list holds one
#                          such word that stands between the word before and the word after it in the list's text, and
#                          those two do not follow each other there: 'the Sun ‘or! Righ-teous-ness' is 'Sun of'. Not where
#                          the word after goes on in the next row, and where a hyphen was read before it only where the
#                          word before is a whole word of the list that makes no word with it. Such a word speaks for no
#                          reading of the row, as SURE_ALIKE's words do (False: off)
SURE_JOIN = True         # and it stays where the list holds the word that it makes with the pieces beside its hyphens: the
#                          hyphen was read, so a syllable stands there ('Bless-' and an unsure 'ed', an unsure 'el-'
#                          before 'der') (False: off)
SURE_ALIKE = 2           # and it stays where every reading of the row as the picture is holds it with the same letters
#                          in its columns, at each size and by each language file (one further file at least): readers
#                          that agree have read the page. A hymn's own syllables are in no list ('ke' of the names of
#                          the notes, the syllables of a hymn in another language than the list's, the first piece of
#                          a word whose letters were misread). Such a word speaks for no reading, since every reading
#                          holds it: how well a reading fits, whether it is whole and whether it is a row at all is
#                          asked without the word, and the reading that is kept has it. 1: only in the readings of
#                          the first file, whose limit SURE is; 2: in those of the further files too, so that a
#                          reading of a further file is set beside a standing one that has the word as well.
#                          (On all scan pages 11 syllables gained and none lost in the full reading, 12 by the
#                          replay and 7 there by the first file alone; the fresh set does not change.) None: off
SOLID = (0.3, 0.9, 0.5)  # a word of two letters or more is no word where this share of the columns of its box is ink from
#                          over the row to under it (a column: this share of it; over and under: this many heights
#                          of the row): the black edge of a scan, a punch hole, a bar line that crosses the row. A
#                          letter fills its column over the row or under it, not both. The picture that Tesseract
#                          gets stays as it is: with the edge painted out it read other words of the row otherwise
#                          (None: off)
BOW = (1.0, 0.45, 0.3, 80, 0.3, 0.5, 0.15, 0.75)   # with a list of words: a word that the list does not hold and
#                          that Tesseract is less sure of than the fourth number, whose box holds a bow after its
#                          letters: one stroke of
#                          ink in each column over the first number of row heights or more, at most the second number
#                          of row heights thick, whose middle rises or falls by the third (a level stroke is a hyphen or
#                          the line of a held syllable). It is the slur of the staff under the row, which touches the
#                          word, and Tesseract reads letters from it ('the' with a slur is 'thes'), or a dash, which
#                          would join two words as a hyphen does: a dash is no hyphen where such a bow runs through
#                          its middle, in its columns and a row height at each side. The word is its letters before
#                          the bow where they are a word of the list and letters of the row stand there: the ink before
#                          the bow fills the last number of the rows of the row or more (the hook of a clef by hand, a
#                          hyphen and a slur alone were read as short words, and do not: 0.61 at most against 0.84 or
#                          more on LitChoir's pages), as many letters as were read stand there by the usual width of a
#                          letter of the row, within the fifth number of letters (0.15 at most where the letters are
#                          the word, 0.49 or more where the bow begins inside a letter), and no letter stands behind
#                          the bow (less than a letter's width of other ink). The ink is looked at in the rows of the
#                          row and the sixth number of row heights over and under it, and a stroke is one stroke
#                          where its middle moves by the seventh number of row heights at most from a column to the
#                          next. A rule for one print in what it trims (three words of one carol, and two words of
#                          two copies by hand). None: off
CLEF = (3.0, 50, 2, 1.5)   # a word that ends within this many staff spaces of the left end of the staff over its row, in
#                          the columns of the clef, and that Tesseract is less sure of than the second number is no
#                          word: the tail of the clef, the brace, a smudge at the edge of the page. The words of a
#                          row begin under its first note; a row that goes on under the clef is read surely there.
#                          The word has the third number of letters or more (a stroke that is read as one letter
#                          has rules of its own) and begins at most the fourth number of staff spaces before the
#                          staff: a label in the margin is another matter. Such a word can hold letters of the
#                          list ('la', 'las') and make a reading win that leaves out a true syllable. (None: off)
CLEF_WHOLE = True        # a reading that lost such a word is not whole, as a reading with a mended word is not
UNREAD = (0.3, 1.5, 0.85, 0.6, 0.5, 0.25, 0.6, 1.6)   # a reading that holds only words of the list is not whole where a
#                          letter stands between two of its words that it did not read: a lone capital O between
#                          "THEE," and "LORD," stood in no reading at one size, that reading was whole, and the other
#                          sizes were not read. The piece is a letter by its ink: as wide as 0.3 to 1.5 heights of the
#                          row, with ink in 0.85 of the row's rows, no more than 0.6 heights over the row and 0.5 under
#                          it (a bar line and a stem go on), 0.25 heights of paper to both words, and strokes 0.6 to 1.6
#                          times those of the row. A rule for one row of LitChoir's scan pages (None: off)
DIGIT_END = ('47', '5')  # behind the letters of a word of the list a 4 or a 7 is a stroke beside the word (a bar line
#                          through the last letter, a full stop, the end of a slur: "THY4", "a4.", "us7"), and a 5 is the
#                          s of a hand where the list holds the word with it ("a5" is "as"). The digits with a bow of
#                          their own (2, 3, 6, 8, 9) stand for a letter by hand as often as for stray ink, and stay
#                          (MEND_WHOLE): the other sizes are read too. Without it a first reading that held only
#                          words of the list beside the stray word won, and a syllable that it misread stayed lost
ROW = 40                 # a row that Tesseract is less sure of than this, over all its letters, is no row of words (stray
#                          ink under a staff: a slur, a hairpin, the ends of stems). None: every row is kept
ROUND_SIDE = ('()[]', '@©')  # the word O with a bracket at one side ('0)', '@)', '©)'): the ring of a large O is read
#                          as a round sign and a bracket. The second: signs that are the word O only so (the sign of a
#                          copyright line has no bracket; of 4 such tokens of LitChoir's scan pages 3 are an O and
#                          one, in a reading of a copy by hand that is not kept, is not). (None: off)
JOINS = '-‐‑‒–—~='     # what a hyphen between two syllables can be read as
STOPS = '.,;:!?'         # a dash after a syllable that ends with one of these is the line of a held syllable, no hyphen
LINES = '_'              # the line after a syllable that is held
ROW_HELD = (0.5, 6, 3)   # with a list of words, a row that Tesseract is not sure of is a row of words all the same
#                          when the list holds the words of this share of its letters, and it has this many letters
#                          or more; only words of this many letters or more count as held (stray ink reads as a row
#                          of short words: 'a nus me a t i le we'). None: off
CUT = (0.3, 2.0, 2, 1, 1.6, 0.2, 1.3)   # two words that Tesseract read as one are cut at a wide gap: the gap is
#                          this share of the row's height or more, and this many times the usual gap between the
#                          letters of the word; each part keeps this many letters or more. Only where each sign of
#                          the word is one piece of ink, so that the gaps can be counted: pieces this many px apart
#                          are one sign, and where one sign is missing, a piece this many times as wide as the usual
#                          piece is two signs that touch. A row whose letters stand all but as far apart, centre to
#                          centre (the distances differ by this share of the usual one at most), is from a
#                          typewriter: there the letters at the two sides of a cut stand this many times the usual
#                          distance apart (None: off)
CUT_VOWEL = True         # no cut where the letters between the cut and the next hyphen of the word hold no vowel: a
#                          piece with no vowel is no syllable ('An-g' and 'els' of 'An-gels', whose A and n touch so
#                          that the pieces of ink stand a sign off; 'UN-DI-VI' and 'D-ED', where a print sets the
#                          letters of one syllable wide apart). Only on a page whose words fit the list of words
#                          (see MEND): in another language a consonant beside a hyphen is a word ('s-a', 'n-am'),
#                          and only the letters of the plain alphabet are judged
STOP_INSIDE = True       # a comma or another stop between two letters of a word ends a word: two words that stand
#                          close were read as one ('Lord,where'). (Without it the list must hold both words: ENDS.)
MEND = (4, 2, 80, 50, 0.2)   # with a list of words: a word of this many letters or more that the list does not hold
#                          becomes the list's word that is one letter away (one letter more, less or other), when
#                          the list holds one such word only, and holds it this often or more. Only a word that
#                          Tesseract is less sure of than the third number is mended. The end of a word changes in
#                          the language itself (stone, stones): there the word is mended only when Tesseract is less
#                          sure of it than the fourth number. And only on a page of whose letters this share or more
#                          stands in words that the list holds: else the page is in another language than the list
#                          (None: off)
MEND_NEAR = True         # (MEND) where the list holds two or more words one letter away, the one that stands with both
#                          of the word's neighbours in the list's text, where only one does: 'the Sunt of' is 'the Sun
#                          of' ('sun' and 'sent' are one letter away, and 'the sun' and 'sun of' are pairs of the
#                          list). Not for a word that Tesseract is sure of or that every reading holds alike (firm):
#                          such a word is a true word that the list lacks as often as not ('of gold in', 'we wish
#                          you'), and the neighbours then name a common word ('god', 'with'). And only in a reading
#                          of the first language file: a further file's reading is chosen by its letters outside the
#                          list (SECOND), and a word mended there made a reading win that had misread two others.
#                          False: off
MEND_TWIN = (('m', 'rn'), ('n', 'ri'), ('m', 'ri'))   # with a list of words: a word of three letters or more that the list does not
#                          hold becomes the list's word that has the two letters where the one letter was read ('bom'
#                          is 'born': an r and an n that touch are an m for Tesseract at every size and with every
#                          file, and it is sure of the m; 'Chnst' is 'Christ': a narrow face joins the r and the i
#                          into an n), where the list holds one such word (None: off)
TWIN_S = True            # (MEND_TWIN) and a word that ends in s, where neither it nor the word without its s is in the
#                          list, is mended so without its s and keeps the s ('spi-nts' is 'spi-rits': the list holds
#                          'spirit' and not 'spirits', and 'saints' was one letter away). The list holds the singular of
#                          nearly every plural (MEND_S).
MEND_WAY = (3, 2, 1, 2)  # (syllables, letters, count, words) a word of this many syllables or more by the hyphens
#                          that were read, which the list does not hold and Tesseract is not sure of, becomes the list's
#                          word that stands with both of its neighbours in the list's text, begins with the same letter
#                          and has as many syllables by the list's way, each syllable at most this many letters from the
#                          piece that was read, where there is one such word only of the list (held this many times or
#                          more: the neighbours choose, not the count). A first syllable whose hyphen was not read is a
#                          word of its own, so the word may be this many read words ('thy New t- wvi- ty, O', the small
#                          letters of one print between the stems of the bass, is 'Na-ti-vi-ty'). The cut follows the
#                          pieces that were read, each syllable with a vowel. 5 rows of LitChoir's scan pages, each
#                          looked at, none of the fresh set (None: off)
MEND_PAIR = 7            # two words side by side that the list does not hold, of this many letters or more together,
#                          become the one word of the list that they are with one letter read otherwise: the end
#                          of a word under a long melody stands far from its start, with no hyphen that was read
#                          ('Al-le-lu la' is 'Al-le-lu-ia'). None: off
PAIR = 3                 # with a list of words that tells which words follow each other (`lex.pairs`, from plain
#                          text): a word of at most this many letters that the list does not hold becomes the
#                          list's word one letter away that the list holds behind the word before it and before
#                          the word after it ('Lord tq have' is 'Lord to have'), where there is one such word
#                          only. A short word is not mended by the list alone: too many words are one letter
#                          away. None: off
PAIR_SEEN = 0.7          # (PAIR) and where no word one letter away stands between the neighbours, the word may be one
#                          letter away from a short word that another reading of the row holds at its place (they
#                          share this much of their width) and that the list does not hold either ('HO-LY cot, HO-LY',
#                          where another reading holds 'cod', is 'god'). None: off
PAIR_OTHER = 0.7         # and a word that does not stand with both of its neighbours in the list's text becomes
#                          the word that another reading of the row holds at its place (they share this much of
#                          their width), where that word stands with both ('at thy night hand' is 'right' in
#                          another reading), and the other readings hold one such word only. None: off
MEND_PAIR_RARE = 20      # two words side by side are mended into one (MEND_PAIR) although the list holds one of
#                          them, where it holds the whole this many times as often ('Al-le-lu la': the list holds
#                          'la' three times and 'alleluia' two hundred times). None: a piece that the list holds
#                          is never joined
MEND_OPEN = True         # a word that a hyphen leaves open at the end of a row ('foun-', the row goes on with
#                          'tain') is not mended by a letter added at its end ('found'): the word is not whole there
MEND_HEAD = True         # a word that a hyphen leaves open at the end of a row and that the list does not hold is the
#                          beginning of a word as the list parts it ('shep-', and the next row goes on with 'herds';
#                          'cher-u-' before 'bim'): it is not mended into a word of the list ('she'), and no word of
#                          another reading takes its place ('thee'), unless that word begins the parted words of the
#                          list more often ('op-' is 'up-': 'up-on')
MEND_BEFORE = 2          # the first word of a row is the rest of the word that the row before leaves open at its
#                          end ('glo-', and the next row begins 'ri-ous') where the list holds the two together:
#                          it is not mended alone ('pious'). A letter of it that was read wrongly is mended by the
#                          whole word ('glo-' and 'yi-ous' is 'glorious') where both pieces have this many letters
#                          or more, and where Tesseract is not sure of the first word and it is no rest of the open
#                          word, the first word of another reading that is one, of this many letters or more, takes
#                          its place ('Moth-' and 'were', another reading begins 'er'). A piece of one letter is a
#                          stray stroke as often as a letter: 'has-' and 'v' is no 'hast'. The row before is the
#                          first row under the staff of the same part in the system before. 0: off
MEND_FRAME = (3, 2, 1)   # the first word of a row ends the word that the row before leaves open, and the syllable
#                          between was misread ('Al-le-', and the next row begins 'fas-ia': the seam of a scan cut the
#                          letters of the row in half): the list holds one word only that begins with the open piece
#                          (this many letters or more) and ends with the last syllable of the first word (the second
#                          number of letters or more), with as many letters between as were read, give or take the
#                          third number, and Tesseract is not sure of the syllable between. The syllable is written
#                          in capitals where its row was read in capitals. (Two rows of LitChoir's scan pages and
#                          none of the fresh set: the row at the seam, and 'FOR-' before 'E — VER-MORE', where the
#                          lone E is lost in its line and a letter added to 'VER' had given the same word.) None: off
MEND_PAGE = True         # the row before the first row of a page is the last row of the page before it in the hymn:
#                          a word that the end of a page leaves open goes on over the page ('Al-le-', and the next page
#                          begins 'lu-ia'), as it does from system to system (MEND_BEFORE). False: a page begins anew
MEND_REST = True         # the first word of a row goes on from the word that the row before leaves open also
#                          where its first syllables make a word of the list with the open piece ('car-', and the
#                          next row begins 'ry-ing': 'carry'): it is not mended alone ('crying'). The open piece
#                          has MEND_BEFORE letters or more, and so have the syllables. False: off
MEND_REST_FIT = 2        # and the letters of such a first word count in the fit of its reading as letters of a word
#                          of the list do: a reading at another size that begins with a word of the list ('Ty-ing')
#                          was as good a fit and won by how sure Tesseract was. The reading is not whole by it.
#                          2: also a first word that is a word of the list with the open piece (MEND_BEFORE). 0: off
MEND_REST_STRAY = (2, 80)   # a word of this many letters or fewer before the word that goes on from the open piece,
#                          of which Tesseract is less sure than this, is stray ink at the start of the row (the
#                          brace, a bar line, the clef): 'pas-', and the next row begins 'he cha'. None: off
SMALL_I = True           # a small i that stands alone as a word is no word, on a page whose words fit the list (see
#                          MEND): the word I is a capital, and the brace, the clef and a bar line beside a row are
#                          read as a small i (61 on LitChoir's scan pages, none of them a typed word). It goes after
#                          the reading of the row is chosen: taken out of each reading, a reading without it was
#                          whole, the other sizes were not read, and 8 syllables were lost for 1. False: off
MEND_S = True            # an s at the end of a word is never taken away and never added by the mending: the list
#                          holds 'sake' and lacks 'sakes', and the page prints 'sakes'
LONE_I = (0.1, 0.6, 0.2, 0.7, 1.5)   # a stroke that stands alone between two words ('|') is the word I where its
#                          ink is a letter: it begins at most LONE_I[0] heights of the band under the band's top and
#                          under LONE_I[1] over it, it ends within LONE_I[2] of the band's foot, and it is LONE_I[3]
#                          to LONE_I[4] times as thick as the strokes of the row's letters. A bar line goes on over
#                          the row; a line by hand and a dashed line are hairlines.
FOUR_A = (0.5, 0.15, 1.0)   # a 4 that stands alone between two words is the letter a where the stem of a note runs into
#                          the top of the a: its box is one letter wide (at most FOUR_A[2] of the band's height) and holds
#                          closed paper (the bowl of the a) whose middle lies at least FOUR_A[0] of the band's height
#                          under the band's top, at most FOUR_A[1] of the band's height squared. The first word of a row
#                          and a 4 with a full stop are the numbers of verses. (A census of every lone 4 in the stored
#                          rows of LitChoir's scan pages at the first size, 50 places: the four that pass are an a with a
#                          stem in it, on three scans of one print and one other; a stem through a hyphen or through an
#                          i, a tie and a number by hand hold no such paper. At other sizes a 4 was read over a word by
#                          hand, a stem on a staff line and a blot: each is wider than a letter. None: off)
SECOND = 1000            # a second language file of Tesseract (SCOREREADER_OCR_SECOND names its folder: the standard or
#                          the 'best' file beside the small one that Tesseract comes with) is a second opinion: where
#                          no reading with the first file holds only words of the list, the row is read with the
#                          second file too, at the three sizes, and the reading that fits the list best is kept. Its
#                          readings are the sizes from SECOND on (SECOND + 40). In the place of the small file the
#                          large one read 26 syllables more and 81 fewer on the clean copies: the limits of how sure
#                          Tesseract is were set with the small file.
SECOND_MORE = 2          # how sure the two files are does not compare: a reading with the second file is kept only
#                          where it leaves fewer letters in words that the list does not hold, and no fewer letters
#                          in words of the list. Words of fewer letters than this do not count as words of the list
#                          there: the large file reads a stroke as the word I.
SECOND_FIRM = True       # a word that the list lacks and that the first file read with the same letters at each of
#                          its sizes is a word of the hymn. A reading of a further file that lacks such a word and
#                          has fewer letters than the reading that stands is not kept ('patience' as 'patence',
#                          'Ison' as 'son'): it counts fewer letters outside the list only because it read the
#                          word shorter.
SECOND_MEND = True       # a word of the second file's reading that the first file read with the same letters is not
#                          mended: two readers that agree have read the page, and the word is one that the list
#                          lacks (False: no word of the second file's reading is mended)
MEND_ODD = 2             # a word that Tesseract is sure of is mended all the same when it holds this many runs of
#                          three letters, its beginning and its end counted, that no word of the list holds: it is no
#                          word of the list's language ('thov', 'lotd'), where 'banner' and 'jews' are (None: off)
MEND_OFTEN = (0.06, 0.012)   # and it is mended all the same when the word that it becomes is one of the list's
#                          commonest: the list holds it this share as often as its commonest word ('thov' is
#                          'thou', at the end of the word too; not a piece of a word whose hyphen was not read,
#                          'glori ous'), or the second share where one such run of three letters is in no word of
#                          the list and the letter is not the word's last ('mishty' is 'mighty') (None: off)
MEND_ALIKE = 2           # a word that every reading of a row holds with the same letters counts as a word that Tesseract
#                          is sure of: it is a true word of the hymn that the list lacks more often than a misread,
#                          and it is mended only as a sure word is (1: every size of the first file; 2: every size
#                          of every file; 0: off)
MEND_WHOLE = True        # a reading with a mended word is not whole: the row is read at the other sizes too, and
#                          the reading that fits best is kept ('Theel' mended, and a syllable left out beside it)
OTHER_SIZE = (0.7, 2)    # with a list of words: the row is read at three sizes and one reading is kept. A word of it
#                          that the list does not hold becomes the word that another size read at its place (the two
#                          share this much of their width), when the list holds that word this often or more and it
#                          is as long, or a letter longer or shorter. A word of the list with an s behind it
#                          stays: the list need not hold that form (None: off)
CROSS = (2.0, 1.8, 1.3, 0.3, 1.9, 3.0, 0.4, 0.25, 0.4)   # a second look at a row that ink crosses: the row is read
#                          again without that ink where no reading of the picture as it is holds only words of the
#                          list. The page is looked at this many staff spaces over and under the row. An upright
#                          stroke as long as the second number of staff spaces and the third of row heights, or one
#                          that comes in over that edge, is a bar line or a stem: it goes outside the letters, and
#                          between them where it runs on past them by the fourth number of staff spaces at both
#                          sides or where no ink hangs on it. The letters stand in the row, made as high as the
#                          fifth number of staff spaces where the row is lower. A slur goes too: one thin stroke
#                          in each column (the eighth number of staff spaces at most) over the sixth number of row
#                          heights or more, that rises or falls by the seventh. Before the slurs are looked for,
#                          an upright stroke is taken away but where it lies between ink that is nearer than the
#                          last number of staff spaces (a slur that crosses a bar line stays whole). None: off
CROSS_LIST = True        # on a page whose words do not fit the list of words (another language, see MEND), the
#                          second look is kept only where it holds more letters in words of the list than the best
#                          reading of the picture as it is: there the list holds few words of either reading, and
#                          how sure Tesseract is does not choose between two pictures
FEW_DASHES = (0.25, 0.25, 1.5, 0.3, 0.85)   # a row of few words (words.SPARSE) that holds a word spread under a long
#                          melody, with runs of hyphens between its syllables ('Al - - - le - - - lu - - - i - - - a'):
#                          Tesseract reads each run as signs and letters ('-Ww-', '+Je«#'), and no reading is a row of
#                          words. A last look reads the picture without the dashes, where no other reading of the row is
#                          a row of words, and a hyphen stands between two words that a dash stood between. A dash is at
#                          most [0] of the band high, [1] to [2] of it wide, with its middle from [3] to [4] of the band
#                          down. Read in the place of the second look, the picture without a hand's dashes was read
#                          otherwise around them, and a row of words was lost (None: off)
FEW_SIZE = 500             # the sizes of that last look are coded under -FEW_SIZE (-540: 40 px high)
ENH_CLAHE = 200            # lazy pre-OCR CLAHE fallback encoded as -(ENH_CLAHE + size)
ENH_OTSU = 300             # lazy pre-OCR Otsu + despeckle fallback encoded as -(ENH_OTSU + size)
ENH_STRETCH = 400          # lazy pre-OCR 1.55x horizontal stretch for condensed sans-serif fonts
ENH_SPLIT = 600            # lazy upper-baseline crop for vertically stacked polyphonic lyric bands
ENH_CHUNK = 700            # lazy word-cluster OCR fallback for slur/melisma-crossed bands (<= -ENH_CHUNK)
ENH_NOMUSIC = 800          # lazy notehead/stem/barline-masked crop for collided handwritten lyric bands
ENH_DESKEW = 900           # lazy italic/cursive shear-deskewed crop for slanted handwritten lyrics
ENH_LYRICNET = 1000        # lazy pure-NumPy local LyricNet CTC fallback for handwritten/cursive lyrics
PLUS_T = True              # handwritten lowercase 't' with a wide crossbar read as '+' ('+he', '+how', '+ion')
HELD = (1.2, 0.25, 0.35)   # the line of a held syllable is taken out of the picture before Tesseract
#                          reads the row: a level line this many times as long as the band is high or longer, this
#                          share of the band's height thick at most, that lies this near the band's lower edge
ENDS = (2, 2, 3, 0.001)   # with a list of words: a word that the list does not hold is parted where the list holds the
#                          words on both sides this often or more, each of this many letters or more. On a page
#                          whose language the list holds, a word of one letter (o, a, I) can be one of the two when
#                          the other one has this many letters or more, and when it is this share of all the words
#                          of the list or more (a list holds stray letters too). And two words are joined that the
#                          list holds as one word (None: off)
ENDS_VOWEL = True        # a piece of two letters or more that holds no vowel is no word there: a list that is made
#                          from typed hymns holds such pieces ('th' of a 'wi-th' that a hymn spreads under two notes),
#                          and 'sav-eth' was parted into 'save' and 'th'. The test only takes a cut away: where it
#                          left the other ways to part a word, it made new cuts ('in-tru')
ENDS_CARRIED = True      # the first word of a row is not parted where it is a word of the list with the word that
#                          the row before leaves open ('a-' and then 'lone': not 'lo' and 'ne'; see MEND_BEFORE)
THREE = (0.0003, 0.0025)  # three words that were read as one ('mercyonus') are parted too, on a page whose language
#                          the list holds: each of them is this share of all the words of the list or more, and a
#                          word of under three letters this share (two cuts need more witness than one; None: off)
PARTS = (1, 0.5)         # with a list of words that shows how its words are parted into syllables (a word written
#                          with hyphens between them): a word that was read in fewer syllables than the list parts it
#                          into is parted as the list does (a scan loses its hyphens, and many a page prints none),
#                          when the list parts it so this many times or more, and in this share of the times that
#                          it holds the word (None: off)
ONE = (2, 3)             # with such a list: pieces that are one word of the list (held this many times or more; up
#                          to this many pieces). A word that the page parts with a hyphen where the list never parts
#                          it, and of which a piece holds no vowel, is one syllable: the page spreads it under its
#                          notes ('wi-th', 'sha-ll'). And two or three read words side by side, of which one is no
#                          word of the list, are one word that a wide gap cut ('mer ciful'): it is parted as the list
#                          parts it. Not joined: a piece of one letter that is no vowel (what a misread leaves), a
#                          piece with a hyphen after it at the end of the row, a piece that is a word with its other
#                          neighbour, and a word that the page parts as the list does (None: off)
ABC = 'abcdefghijklmnopqrstuvwxyz'
VOWELS = 'aeiouy'
LABEL = True             # the first word of a row with a colon behind it ('Ison:', 'Refrain:') is a label: where the
#                          list does not hold it, it is not parted into two words that the list holds ('Is on:')
FIRST = (50, 80)         # the first row under a staff holds the first verse. Where Tesseract is less sure of its
#                          letters than the first number (of 100, the picture as it is) and as sure of the next row
#                          under the staff as the second, the first row is stray ink (a note by hand, a heading)
#                          and the next row holds the words. A first row with no letter at all is stray too
_DYNAMIC_TOKENS = frozenset({
    'p', 'pp', 'ppp', 'pppp', 'f', 'ff', 'fff', 'ffff', 'mf', 'mp', 'fp', 'sf', 'sfz', 'sfp',
    'rf', 'rfz', 'cresc', 'crescendo', 'decresc', 'decrescendo', 'dim', 'dimin', 'diminuendo',
    'rit', 'ritard', 'ritardando', 'rall', 'rallentando', 'accel', 'accelerando',
    'allarg', 'allargando', 'tempo', 'a', 'e', 'con', 'moto', 'brio', 'molto', 'poco',
    'piu', 'meno', 'legato', 'leggiero', 'possibile', 'staccato', 'tenuto', 'ten',
    'marcato', 'dolce', 'espress', 'espressivo', 'vivace', 'andante', 'andantino',
    'moderato', 'allegro', 'allegretto', 'adagio', 'largo', 'larghetto', 'lento',
    'presto', 'prestissimo', 'grave', 'maestoso', 'cantabile', 'sostenuto', 'sempre',
    'subito', 'simile', 'fine', 'unison', 'solo', 'tutti', 'div', 'divisi', 'unis',
    'tacet', 'attacca', 'da', 'capo', 'dal', 'segno', 'al', 'coda', 'semzanl',
})
_STRICT_MUSICAL = _DYNAMIC_TOKENS - {'a', 'e', 'con', 'al', 'da', 'grave', 'fine', 'ten'}
TWIN = (1.0, 0.5, 128)     # one row that the page prints at two heights (scorereader.words.HEIGHTS) is read as two rows,
#                          and their readings are joined: each keeps the syllables in its own columns (its letters, and
#                          this many staff spaces past them, at most to the middle between the two rows' letters), and
#                          drops those in the other row's columns, where it read the other row's letters cut in half; a
#                          syllable past both keeps the row whose rows hold this share of its ink or more (ink: darker
#                          than this). None: off


def program() -> str | None:
    """The path of Tesseract on this computer, or None when it is not installed."""
    return shutil.which(setting('TESSERACT', PROGRAM))


def available() -> bool:
    return program() is not None


def language() -> str:
    """Active Tesseract language code(s) resolved from SCOREREADER_OCR_LANGUAGE / --language."""
    return scripts.resolve_language(setting('OCR_LANGUAGE', LANGUAGE), default=LANGUAGE)


def _discover_ocr_packs() -> tuple[set[str], dict[str, str | None], dict[str, list[str]]]:
    """Discovers all installed Tesseract packs across default tessdata and SCOREREADER_OCR_SECOND folders.

    Returns `(all_have, primary_dir_by_code, extra_dirs_by_code)`.
    """
    prog = program()
    if not prog:
        return set(), {}, {}
    def_have = scripts.installed_tesseract_langs(prog)
    sec_folders = [
        folder for folder in (setting('OCR_SECOND') or '').split(os.pathsep)
        if folder and os.path.isdir(folder)
    ]
    sec_have = [(folder, scripts.installed_tesseract_langs(prog, folder)) for folder in sec_folders]
    all_have = set(def_have)
    for _, sh in sec_have:
        all_have |= sh
    primary_by_code: dict[str, str | None] = {}
    extra_by_code: dict[str, list[str]] = {}
    for code in all_have:
        if code in def_have:
            primary_by_code[code] = None
            extra_by_code[code] = [f for f, sh in sec_have if code in sh] if SECOND else []
        else:
            holders = [f for f, sh in sec_have if code in sh]
            primary_by_code[code] = holders[0] if holders else None
            extra_by_code[code] = holders[1:] if (SECOND and len(holders) > 1) else []
    return all_have, primary_by_code, extra_by_code


def resolve_ocr_languages(
    lang_spec: str | None = None,
) -> tuple[str, dict[str, str], list[str], dict[str, str | None], dict[str, list[str]]]:
    """Resolves active OCR language(s) across default tessdata and SCOREREADER_OCR_SECOND folders,
    applying sibling-script fallbacks (e.g. `chu -> rus`, `grc -> ell`) when needed.

    For `'auto'`, fast-paths immediately to `'eng'` (or the sole installed supported pack) when only one
    liturgical script pack is installed; otherwise returns `'auto'` with candidate pack folder mappings.

    Returns `(effective_lang, fallbacks_used, missing_codes, primary_dir_by_code, extra_dirs_by_code)`.
    """
    raw_spec = scripts.resolve_language(
        lang_spec if lang_spec is not None else setting('OCR_LANGUAGE', LANGUAGE),
        default=LANGUAGE,
    )
    prog = program()
    if not prog:
        return raw_spec, {}, [], {}, {}
    all_have, all_primary, all_extra = _discover_ocr_packs()
    if scripts.is_auto_language(raw_spec):
        primary_cands, has_ron = scripts.auto_language_candidates(all_have)
        if len(primary_cands) == 1 and not has_ron:
            sole = primary_cands[0]
            return sole, {}, [], {sole: all_primary.get(sole)}, {sole: all_extra.get(sole, [])}
        cand_codes = list(primary_cands) + (['ron'] if has_ron else [])
        return (
            'auto',
            {},
            [],
            {c: all_primary.get(c) for c in cand_codes},
            {c: all_extra.get(c, []) for c in cand_codes},
        )
    eff_lang, fallbacks, missing = scripts.resolve_installed_languages(raw_spec, all_have)
    primary_by_code = {code: all_primary.get(code) for code in eff_lang.split('+')}
    extra_by_code = {code: all_extra.get(code, []) for code in eff_lang.split('+')}
    return eff_lang, fallbacks, missing, primary_by_code, extra_by_code


def language_fallbacks(lang_spec: str | None = None) -> dict[str, str]:
    """Returns `{requested_code: fallback_code}` for any active sibling-script Tesseract fallback."""
    _, fallbacks, _, _, _ = resolve_ocr_languages(lang_spec)
    return fallbacks


def missing_languages(lang_spec: str | None = None) -> list[str]:
    """Returns any requested Tesseract traineddata codes missing from both default and --second folders."""
    _, _, missing, _, _ = resolve_ocr_languages(lang_spec)
    return missing


def second_files(lang_spec: str | None = None) -> list[str]:
    """The folders of further language files of Tesseract (SCOREREADER_OCR_SECOND: one folder, or several with the
    path separator between them), each when it holds the file of the language that is read. Tesseract comes with a
    small file; its standard and its 'best' file hold a larger network that reads other words wrongly than the
    small one, and than each other. See SECOND."""
    if not SECOND:
        return []
    eff_lang, _, _, _, extra_by_code = resolve_ocr_languages(lang_spec)
    if eff_lang == 'auto':
        return []
    codes = eff_lang.split('+')
    if not codes or not extra_by_code:
        return []
    first_extras = extra_by_code.get(codes[0], [])
    return [folder for folder in first_extras if all(folder in extra_by_code.get(c, []) for c in codes[1:])]


def _encode_tesseract_input(crop: np.ndarray) -> bytes:
    """Encodes a lyric crop in-memory for `tesseract stdin stdout` (zero disk I/O).

    Uses raw binary PGM (P5) for 2D uint8 grayscale crops (zero zlib compression overhead and
    byte-identical TSV output on Tesseract 5.x) and lossless uncompressed PNG otherwise.
    """
    if crop.ndim == 2 and crop.dtype == np.uint8:
        h, w = crop.shape
        return f'P5\n{w} {h}\n255\n'.encode('ascii') + np.ascontiguousarray(crop).tobytes()
    ok, buf = cv2.imencode('.png', crop, [cv2.IMWRITE_PNG_COMPRESSION, 0])
    return buf.tobytes() if ok else b''


def _line(crop: np.ndarray, folder: str = '', name: str = '', files: str | None = None,
          lang: str | None = None, psm: str = '7') -> list[tuple[str, int, int, float]]:
    """The words of one line of text: (text, left, right, how sure) each, in the crop's px. `files`: the folder of
    another language file than the one that Tesseract comes with."""
    if crop is None or crop.size == 0:
        return []
    payload = _encode_tesseract_input(crop)
    if not payload:
        return []
    use_lang = lang or language()
    if use_lang == 'auto':
        use_lang = LANGUAGE
    # One thread: on a line of text Tesseract's threads only wait for each other, most of all on a busy computer.
    # The table of the words is asked for by its setting, not by the config file 'tsv': a folder with only a
    # language file has no config files.
    cmd = [program(), 'stdin', 'stdout', '--psm', psm, '-l', use_lang]
    if files:
        cmd.extend(['--tessdata-dir', files])
    cmd.extend(['-c', 'tessedit_create_tsv=1'])
    done = subprocess.run(cmd, input=payload, capture_output=True, check=False,
                          env=dict(os.environ, OMP_THREAD_LIMIT='1'))
    stdout = done.stdout.decode('utf-8', errors='replace') if isinstance(done.stdout, bytes) else (done.stdout or '')
    found = []
    for row in stdout.splitlines()[1:]:
        cells = row.split('\t')
        if len(cells) < 12 or cells[0] != '5' or not cells[11].strip():
            continue
        tok = scripts.normalize_lyric(cells[11].strip())
        if tok:
            found.append((tok, int(cells[6]), int(cells[6]) + int(cells[8]), float(cells[10])))
    if len(found) >= 2 and any(found[i][1] > found[i + 1][1] for i in range(len(found) - 1)):
        found.sort(key=lambda item: (item[1], item[2]))
    return found


# ---------------------------------------------------------------------------
# General Orthodox Liturgical Multilingual Vocabulary & Arabic Rasm / Tatweel Helpers
# ---------------------------------------------------------------------------

# Alphabetically sorted general liturgical single-word vocabularies (never score-specific phrases),
# used strictly for conservative OCR candidate voting, touching-word splitting, and 1-edit typo mending.
_LITURGICAL_VOCAB_RAW: dict[str, tuple[str, ...]] = {
    'ara': (
        'آب', 'آمين', 'أبانا', 'أبد', 'أبدا', 'أبواب', 'أثيم', 'أجبني', 'أجل', 'أحدا',
        'أحب', 'أحببت', 'أحشاء', 'أحيانا', 'أخزى', 'أخطأنا', 'أرح', 'أرض', 'أرسل', 'أشرق',
        'أشرقت', 'أعداء', 'أعظم', 'أعمال', 'أعيننا', 'أفواهنا', 'أقام', 'أقداس', 'أكليل', 'ألست',
        'أمام', 'أمامك', 'أمس', 'أمم', 'أمنا', 'أمه', 'أمين', 'أن', 'أنا', 'أنت',
        'أنتم', 'أنعم', 'أنفسنا', 'أنقذنا', 'أنوار', 'أورشليم', 'أول', 'أيام', 'أيضا', 'أيها',
        'إبراهيم', 'إكليل', 'إلا', 'إله', 'إلها', 'إلهنا', 'إلهي', 'إلى', 'إلياس', 'إليك',
        'إليكم', 'إلينا', 'إن', 'إنجيل', 'إنك', 'إنه', 'إني', 'إياك', 'إيانا', 'إيمان',
        'ابتهاج', 'ابتهجوا', 'ابن', 'ابنه', 'اتكلت', 'اثنين', 'اجعل', 'اجعلنا', 'احفظ', 'احفظنا',
        'ارحم', 'ارحمني', 'ارحمنا', 'ارفعوا', 'اسجدوا', 'اسم', 'اسمك', 'اسمه', 'اسمع', 'اشف',
        'اصطفى', 'اعضد', 'اعط', 'اعطنا', 'اغفر', 'افتقد', 'افتح', 'افرحوا', 'افرحي', 'اقبل',
        'الأبرار', 'الأبد', 'الأبدي', 'الأرض', 'الأزلي', 'الأشرار', 'الأطهار', 'الأعالي', 'الأعداء', 'الأعظم',
        'الأقداس', 'الأمم', 'الأموات', 'الأول', 'الأيام', 'الآب', 'الآن', 'الابن', 'الابتهال', 'الاتضاع',
        'الانبعاث', 'البشر', 'البهائم', 'البيعة', 'التسبيح', 'التسبحة', 'التقدمة', 'التوبة', 'الثالوث', 'الثلاثة',
        'الجالس', 'الجحيم', 'الجسد', 'الجميع', 'الجنة', 'الحاضرين', 'الحافظ', 'الحزن', 'الحق', 'الحقيقي',
        'الحكمة', 'الحمل', 'الحنان', 'الحي', 'الحياة', 'الخاطئ', 'الخالق', 'الخلاص', 'الخطأة', 'الخطيئة',
        'الخليقة', 'الخيرات', 'الدائم', 'الدائمة', 'الدم', 'الدهر', 'الدهور', 'الذبيحة', 'الذي', 'الذين',
        'الرئيس', 'الرؤوف', 'الراحة', 'الراقد', 'الراقدين', 'الرب', 'الرجاء', 'الرحمة', 'الرحيم', 'الرسل', 'الروح', 'الزمان', 'الساجدين',
        'الساكن', 'السبح', 'السجود', 'السر', 'السلام', 'السلطان', 'السماء', 'السماوات', 'السماوي', 'السيد',
        'السيدة', 'الشاروبيم', 'الشاهد', 'الشعب', 'الشعوب', 'الشفاعة', 'الشكر', 'الشمس', 'الشهداء', 'الصالح',
        'الصبر', 'الصديق', 'الصديقين', 'الصلاة', 'الصليب', 'الصوم', 'الضابط', 'الضعفاء', 'الضلال', 'الطاهر',
        'الطاهرة', 'الطوباوي', 'الطوبى', 'الظلام', 'الظفر', 'العالم', 'العالمين', 'العباد', 'العبد', 'العذراء',
        'العرش', 'العظيم', 'العظيمة', 'العلي', 'العمر', 'العود', 'العين', 'الغلبة', 'الغفران', 'الفادي',
        'الفرح', 'الفردوس', 'الفصح', 'الفضائل', 'القائم', 'القبر', 'القبور', 'القدس', 'القدوس', 'القدير',
        'القديس', 'القديسة', 'القديسين', 'القربان', 'القلب', 'القلوب', 'القوة', 'القوي', 'القيامة', 'الكاهن',
        'الكريم', 'الكل', 'الكلمة', 'الكنيسة', 'الكهنة', 'الكون', 'اللائق', 'الليل', 'الله', 'اللهم',
        'المؤمنين', 'الماء', 'المائتين', 'المبارك', 'المباركة', 'المتأنس', 'المتعالي', 'المجد', 'المحب', 'المخلص',
        'المدبر', 'المرسلين', 'المسبح', 'المستحق', 'المسكونة', 'المسيح', 'المشرف', 'المصلي', 'المصلوب', 'المعزي',
        'المعظم', 'المغفرة', 'المقدس', 'المقدسة', 'المكان', 'الملائكة', 'الملك', 'الملكوت', 'الممتلئة', 'المنير',
        'الموت', 'الموتى', 'المولود', 'المياه', 'الميلاد', 'الناس', 'الناطق', 'النبأ', 'النبي', 'النعمة',
        'النفس', 'النفوس', 'النهار', 'النور', 'الهادي', 'الهيكل', 'الواحد', 'الواهب', 'الوالدة', 'الوحيد',
        'الوديع', 'الوصايا', 'اليوم', 'امتلأت', 'امح', 'امش', 'انتصر', 'انظر', 'اهدنا', 'باسم',
        'باسمه', 'بالحق', 'بالروح', 'بالصليب', 'بالفرح', 'بالقديسين', 'بالقوة', 'بالقيامة', 'بالمجد', 'بالموت',
        'بالنعمة', 'بارك', 'باركي', 'باركنا', 'باركوا', 'باكرا', 'بتول', 'بحر', 'بخور', 'بدء',
        'بدون', 'برحمتك', 'بركة', 'بسلام', 'بشفاعة', 'بصلوات', 'بطرس', 'بعضنا', 'بفرح', 'بك',
        'بكل', 'بل', 'بلا', 'بما', 'بنعمتك', 'بني', 'بهاء', 'بهذا', 'بولس', 'بيت',
        'بين', 'تبارك', 'تباركت', 'تحت', 'تسبح', 'تسبحة', 'تسبحك', 'تشفع', 'تشفعي', 'تعال',
        'تعالوا', 'تعظم', 'تغفر', 'تقبل', 'تقدس', 'تقديس', 'تكون', 'تلاميذ', 'تمجد', 'تمجيد',
        'تنهد', 'تهلل', 'تهللوا', 'تواضع', 'توبة', 'ثابت', 'ثالوث', 'ثبات', 'ثلاثة', 'ثمر',
        'جالس', 'جبل', 'جدد', 'جسد', 'جسدك', 'جعل', 'جلال', 'جلالك', 'جمع', 'جميع',
        'جميعا', 'جنود', 'جنس', 'جهاد', 'حاضر', 'حافظ', 'حب', 'حتى', 'حزن', 'حسنا',
        'حفظ', 'حق', 'حقا', 'حكمة', 'حكمتك', 'حمل', 'حنان', 'حول', 'حي', 'حياة',
        'حياتنا', 'حيث', 'حين', 'خاطئ', 'خالق', 'خبز', 'خلاص', 'خلاصك', 'خلاصنا', 'خلق',
        'خلقت', 'خليقة', 'خطايانا', 'خوف', 'خير', 'خيرات', 'دائم', 'دائما', 'داود', 'دخل',
        'دعا', 'دم', 'دمك', 'دمه', 'دهر', 'دهور', 'دون', 'ذاتك', 'ذبيحة', 'ذكر',
        'ذكرى', 'ذلك', 'ذهب', 'رئيس', 'رؤوف', 'راحة', 'رب', 'ربنا', 'ربي', 'رجاء', 'رجائنا',
        'رحمة', 'رحمتك', 'رحيم', 'رسول', 'رضى', 'رفع', 'روح', 'روحك', 'روحه', 'روحي',
        'زمان', 'سائر', 'سابح', 'ساجد', 'ساكن', 'سبح', 'سبحا', 'سبحوا', 'سبحي', 'سجود',
        'سر', 'سريعا', 'سلام', 'سلاما', 'سلامك', 'سلطان', 'سلطانك', 'سماء', 'سمع', 'سنين',
        'سيد', 'سيدنا', 'سيدي', 'سيرة', 'شاهد', 'شعب', 'شعبك', 'شعوب', 'شفاعة', 'شفاء',
        'شكر', 'شمس', 'شهيد', 'شهداء', 'شيء', 'صالح', 'صانع', 'صباح', 'صبر', 'صديق',
        'صرخ', 'صعد', 'صلاة', 'صلاتنا', 'صلوات', 'صليب', 'صليبك', 'صوت', 'صوتك', 'صوم',
        'ضابط', 'ضلال', 'ضياء', 'طاهر', 'طاهرة', 'طهر', 'طهرنا', 'طوبى', 'طويل', 'ظفر',
        'ظلام', 'ظهر', 'عالم', 'عالما', 'عبر', 'عبد', 'عبدك', 'عبيد', 'عبيدك', 'عجيب',
        'عدو', 'عذراء', 'عرش', 'عريس', 'عز', 'عظيم', 'عظيمة', 'عظم', 'عظموا', 'عفو',
        'على', 'عليك', 'علينا', 'عليهم', 'عمر', 'عمل', 'عن', 'عنا', 'عند', 'عهد',
        'عود', 'عون', 'عين', 'غالب', 'غريب', 'غفران', 'غلب', 'غير', 'فادينا', 'فرح',
        'فرحا', 'فردوس', 'فصح', 'فقط', 'فم', 'فوق', 'في', 'فيك', 'فينا', 'فيها',
        'فيه', 'قائم', 'قال', 'قام', 'قبر', 'قبل', 'قد', 'قدس', 'قدسا', 'قدسك',
        'قدوس', 'قدير', 'قديس', 'قديسين', 'قربان', 'قريب', 'قلب', 'قلبي', 'قلوبنا', 'قوة',
        'قوتك', 'قول', 'قوي', 'قيامة', 'قيامتك', 'كائن', 'كامل', 'كان', 'كاهن', 'كبير',
        'كثير', 'كثيرة', 'كرحمتك', 'كريم', 'كل', 'كلمة', 'كنيسة', 'كهنوت', 'كون', 'كي',
        'كيريه', 'كيف', 'لا', 'لأجل', 'لأن', 'لأنك', 'لأنه', 'لإلهنا', 'لئلا', 'لبس',
        'لحم', 'لك', 'لكم', 'لكي', 'للأبد', 'للآب', 'للاب', 'للبشر', 'للذين', 'للرب',
        'للعالم', 'للقديسين', 'للكل', 'لله', 'للمسيح', 'للملك', 'لم', 'لمن', 'لن', 'لنا',
        'له', 'لهم', 'لو', 'لي', 'ليس', 'ليكن', 'ليل', 'مؤمن', 'ماء', 'مبارك',
        'مباركة', 'متى', 'مثل', 'مجد', 'مجدا', 'مجدك', 'مجده', 'محب', 'محبة', 'مخلص',
        'مخلصنا', 'مدبر', 'مدينة', 'مرسل', 'مريم', 'مسبح', 'مستحق', 'مسكن', 'مسكونة', 'مسيح',
        'مشرق', 'مصلوب', 'مضى', 'مع', 'معزي', 'معظم', 'معكم', 'معنا', 'مغفرة', 'مقدس',
        'مقدسة', 'مكان', 'ملائكة', 'ملك', 'ملكا', 'ملكك', 'ملكنا', 'ملكوت', 'ملكوتك', 'ممتلئة',
        'من', 'منذ', 'منك', 'منها', 'منه', 'منير', 'موت', 'موسى', 'مولود', 'ميلاد',
        'نؤمن', 'نار', 'ناس', 'ناطق', 'نبارك', 'نباركك', 'نبي', 'نحن', 'نحو', 'ندعو',
        'نرتل', 'نسبح', 'نسبحك', 'نسجد', 'نسألك', 'نشكر', 'نشكرك', 'نصرخ', 'نصيب', 'نطلب',
        'نعبد', 'نعترف', 'نعظم', 'نعظمك', 'نعمة', 'نعمتك', 'نفس', 'نفسي', 'نفوس', 'نفوسنا',
        'نقي', 'نهار', 'نور', 'نورك', 'نوره', 'نياحا', 'نيح', 'ها', 'هذا', 'هذه', 'هكذا', 'هللويا',
        'هم', 'هنا', 'هو', 'هي', 'هيكل', 'واحد', 'واحدا', 'وارحم', 'وارحمنا', 'واهب',
        'والأبد', 'والأرض', 'والآن', 'والابن', 'والحق', 'والحياة', 'والخلاص', 'والدهور', 'والروح', 'والسلام',
        'والعذراء', 'والغلبة', 'والقوة', 'والقيامة', 'والمجد', 'والملك', 'والنور', 'والدة', 'واستجب', 'وجد',
        'وجع', 'وجه', 'وجهك', 'وحده', 'وحيد', 'وديع', 'وسط', 'وصايا', 'وطئ', 'وعلى',
        'وقام', 'وقت', 'وقدوس', 'وقوة', 'وكل', 'ولا', 'ولد', 'ولكن', 'وللدائمين', 'ولله',
        'وما', 'ومع', 'وملكوت', 'ومن', 'وهب', 'وهو', 'ووطئ', 'ووهب', 'ويبارك', 'يا',
        'يأتي', 'يبارك', 'يبقى', 'يتراءف', 'سبيل', 'يجلس', 'يحب', 'يحفظ', 'يحيي', 'يخلص',
        'يد', 'يدك', 'يديه', 'يديك', 'يرحم', 'يرحمنا', 'يرسل', 'يسجد', 'يسوع', 'يشفع',
        'يصلي', 'يضيء', 'يعطي', 'يعظم', 'يغفر', 'يفرح', 'يقبل', 'يقدس', 'يقول', 'يقوم',
        'يكون', 'يمجد', 'يمين', 'يموت', 'ينبوع', 'ينجينا', 'ينير', 'يوم',
    ),
    'grc': (
        'ἀγάπη', 'ἄγγελοι', 'ἀγγέλων', 'ἁγία', 'ἅγιε', 'ἅγιοι', 'ἅγιον', 'ἅγιος', 'ἁγίου', 'ἁγίων',
        'ἀθάνατε', 'ἀθάνατος', 'αἷμα', 'αἰνεῖτε', 'αἴνεσις', 'αἰών', 'αἰῶνα', 'αἰῶνας', 'αἰώνιος', 'αἰώνων',
        'ἀληθείᾳ', 'ἀληθινός', 'ἀληθῶς', 'ἀλλά', 'ἀλληλούϊα', 'ἁμαρτία', 'ἁμαρτίας', 'ἁμαρτωλῶν', 'ἀμήν', 'ἀνάβασις',
        'ἀνάπαυσιν', 'ἀνάπαυσον', 'ἀνάστασιν', 'ἀνάστασις', 'ἀνέστη', 'ἀνέστης', 'ἄνθρωπον', 'ἄνθρωπος', 'ἀνθρώπων', 'ἄξιον',
        'ἀξίως', 'ἅπαντα', 'ἀπό', 'ἀπόστολοι', 'ἄρτον', 'ἀρχή', 'αὐτοῦ', 'αὐτῷ', 'ἄφεσιν', 'βασιλεία',
        'βασιλείαν', 'βασιλεῦ', 'βασιλεύς', 'βασιλέως', 'βίος', 'βοήθησον', 'βουλή', 'γάρ', 'γενηθήτω', 'γένος',
        'γῆ', 'γῆν', 'γῆς', 'γλῶσσα', 'δάκρυα', 'δαυΐδ', 'δέ', 'δεῦτε', 'δέησιν', 'δέξαι',
        'δέσποτα', 'δεσπότης', 'διά', 'δίκαιοι', 'δικαιοσύνη', 'διό', 'δόξα', 'δόξαν', 'δόξῃ', 'δοξάζομεν',
        'δοῦλε', 'δοῦλοι', 'δοῦλον', 'δοῦλος', 'δούλου', 'δούλους', 'δούλων', 'δύναμις', 'δυνάμει', 'δῶρον',
        'ἐάν', 'ἐγένετο', 'ἐγώ', 'ἔθνη', 'εἰ', 'εἴη', 'εἰμί', 'εἶπεν', 'εἰρήνη', 'εἰρήνην',
        'εἰρήνῃ', 'εἰς', 'εἷς', 'εἰσάκουσον', 'ἐκ', 'ἐκκλησία', 'ἐλέησον', 'ἔλεος', 'ἐλέους', 'ἐλθέ',
        'ἐλπίς', 'ἐμοί', 'ἐν', 'ἕνεκεν', 'ἐνώπιον', 'ἐκ', 'ἐξ', 'ἐξουσία', 'ἐπάκουσον', 'ἐπί', 'ἔργα',
        'ἔρχεται', 'ἐσμέν', 'ἐστίν', 'ἔτι', 'εὐλογεῖτε', 'εὐλογημένη', 'εὐλογητός', 'εὐλόγησον', 'εὐχαριστοῦμεν', 'ἔχομεν',
        'ἕως', 'ζωή', 'ζωήν', 'ζωῆς', 'ζῶν', 'ἡ', 'ἡμέρα', 'ἡμέρας', 'ἡμᾶς', 'ἡμῖν',
        'ἡμῶν', 'θάλασσα', 'θάνατον', 'θάνατος', 'θανάτου', 'θανάτῳ', 'θέλημα', 'θεέ', 'θεόν', 'θεός',
        'θεοτόκε', 'θεοτόκον', 'θεοτόκος', 'θεοῦ', 'θεῷ', 'θρόνος', 'θυσία', 'ἰδού', 'ἱερεύς', 'ἰησοῦ',
        'ἰησοῦς', 'ἵνα', 'ἰσχυρός', 'καθαρά', 'καί', 'καιρός', 'καρδία', 'καρδίας', 'κατά', 'κεφαλή',
        'κόσμον', 'κόσμος', 'κόσμου', 'κράτος', 'κρίσις', 'κτίσις', 'κύριε', 'κύριον', 'κύριος', 'κυρίου',
        'κυρίῳ', 'λαόν', 'λαός', 'λαοῦ', 'λόγον', 'λόγος', 'λόγου', 'λύτρωσιν', 'μακάριοι', 'μακαρία',
        'μαρία', 'μάρτυρες', 'μέγα', 'μέγας', 'μεγάλη', 'μεγαλύνομεν', 'μετά', 'μή', 'μήτηρ', 'μητέρα',
        'μνήμασι', 'μνήμη', 'μόνος', 'μονογενής', 'μυστήριον', 'ναός', 'νεκροί', 'νεκρῶν', 'νίκη', 'νόμος',
        'νύξ', 'νῦν', 'ὁ', 'ὁδός', 'οἱ', 'οἶκος', 'οἰκουμένη', 'ὄμμα', 'ὄνομα', 'ὀνόματι',
        'ὅτι', 'οὐ', 'οὐκ', 'οὐρανέ', 'οὐρανοί', 'οὐρανοῖς', 'οὐρανόν', 'οὐρανός', 'οὐρανοῦ', 'οὐρανῶν',
        'οὗτος', 'ὀφθαλμοί', 'πάθη', 'πάλιν', 'πάντα', 'πάντας', 'πάντες', 'πάντοτε', 'πάντων', 'παρά',
        'παράκλητε', 'παρθένε', 'παρθένον', 'παρθένος', 'πᾶσα', 'πᾶσαν', 'πᾶσι', 'πατέρα', 'πατήρ', 'πατήσας',
        'πατρί', 'πατρός', 'πίστις', 'πνεῦμα', 'πνεύματι', 'πνεύματος', 'ποίμνη', 'πόλις', 'πολύέλεος', 'πρεσβείαις',
        'πρό', 'πρός', 'προσκυνήσωμεν', 'προσκυνοῦμεν', 'προφήτης', 'πρῶτος', 'πύλαι', 'πῦρ', 'σάρκα', 'σάρξ',
        'σέ', 'σήμερον', 'σιών', 'σκότος', 'σοί', 'σοῦ', 'σου', 'σοφία', 'σπλάγχνα', 'σταυρόν',
        'σταυρός', 'σταυροῦ', 'σταυρῷ', 'στόμα', 'σύ', 'σύν', 'σῶμα', 'σῶσον', 'σωτήρ', 'σωτῆρα',
        'σωτηρία', 'σωτηρίαν', 'τά', 'τάφος', 'τάφῳ', 'τέκνα', 'τήν', 'τῆς', 'τίμιον', 'τίς',
        'τό', 'τοῖς', 'τόν', 'τόπος', 'τοῦ', 'τούς', 'τριάς', 'τρισάγιον', 'τῷ', 'τῶν',
        'ὕδωρ', 'υἱέ', 'υἱόν', 'υἱός', 'υἱοῦ', 'υἱῷ', 'ὑμᾶς', 'ὑμῖν', 'ὕμνος', 'ὑμνοῦμεν',
        'ὑπέρ', 'ὕψιστος', 'φιλάνθρωπε', 'φιλάνθρωπος', 'φόβος', 'φωνή', 'φῶς', 'φωτός', 'χαῖρε', 'χαρά',
        'χαρισάμενος', 'χάρις', 'χάριν', 'χείρ', 'χερουβίμ', 'χριστέ', 'χριστόν', 'χριστός', 'χριστοῦ', 'χριστῷ',
        'χρόνος', 'ψάλλομεν', 'ψαλμός', 'ψυχή', 'ψυχήν', 'ψυχῆς', 'ψυχῶν', 'ὦ', 'ὥρα', 'ὡς', 'ὡσαννά',
    ),
    'rus': (
        'аллилуиа', 'аллилуйя', 'аминь', 'ангел', 'ангели', 'апостоли', 'без', 'безсмертный', 'бессмертный', 'благ',
        'благая', 'благий', 'благо', 'благодать', 'благословен', 'благослови', 'благословите', 'блажени', 'бог', 'бога',
        'богородице', 'богородицу', 'богу', 'боже', 'божий', 'божия', 'болезнь', 'буди', 'будет', 'бысть',
        'век', 'века', 'веки', 'веков', 'велия', 'вера', 'вечная', 'вечный', 'вечную', 'виждь',
        'вкусите', 'владыко', 'владычице', 'во', 'вода', 'воистину', 'воля', 'вонми', 'воскрес', 'воскресе',
        'воскресение', 'воскресшаго', 'воспоем', 'воспойте', 'все', 'всегда', 'всей', 'всем', 'всех', 'вся',
        'всякое', 'вышних', 'глас', 'гласом', 'господа', 'господеви', 'господи', 'господь', 'господу', 'грех',
        'грехи', 'грехов', 'гроб', 'гробе', 'гробех', 'грядет', 'да', 'даждь', 'днесь', 'даровав',
        'даруй', 'дева', 'дево', 'день', 'десница', 'дивен', 'дне', 'дни', 'до', 'дом',
        'достойно', 'дух', 'духа', 'духом', 'духу', 'душа', 'души', 'душу', 'единый', 'еже',
        'еси', 'есть', 'же', 'жертва', 'жив', 'живот', 'живота', 'жизнь', 'за', 'закон',
        'зане', 'заступи', 'земле', 'земли', 'земля', 'и', 'ибо', 'иже', 'из', 'избави',
        'иисус', 'иисуса', 'иисусе', 'им', 'имамы', 'имя', 'истина', 'истинный', 'к', 'ко',
        'крест', 'креста', 'крестом', 'кресту', 'крепкий', 'кровь', 'кто', 'лице', 'любовь', 'люди',
        'людий', 'мария', 'мати', 'матерь', 'мертвых', 'милость', 'милостив', 'мир', 'мира', 'мире',
        'миром', 'многая', 'мой', 'молитва', 'молитвами', 'молим', 'молимся', 'молитвы', 'мученицы', 'мы',
        'на', 'над', 'нам', 'нами', 'нас', 'наш', 'наша', 'нашего', 'нашей', 'нашем',
        'наши', 'наших', 'не', 'небеса', 'небесех', 'небесный', 'небо', 'невеста', 'неже', 'но',
        'новый', 'нощь', 'ны', 'ныне', 'о', 'обитель', 'око', 'он', 'осанна', 'от',
        'отец', 'отца', 'отцу', 'отче', 'паки', 'память', 'паче', 'песнь', 'петр', 'плоть',
        'по', 'победа', 'подобает', 'поем', 'пойте', 'покой', 'поклонимся', 'поклоняемся', 'покрой', 'помилуй',
        'помяни', 'поправ', 'посреди', 'правда', 'праведнии', 'пресвятая', 'престол', 'пречистая', 'прииди', 'приидите',
        'приими', 'присно', 'пророк', 'прости', 'путь', 'раб', 'раба', 'рабов', 'рабы', 'ради',
        'радость', 'радуйся', 'радуйтеся', 'рай', 'руце', 'с', 'сам', 'свет', 'свете', 'святая',
        'святаго', 'святей', 'святии', 'святый', 'святым', 'святых', 'свят', 'се', 'сердце', 'сила',
        'силы', 'слава', 'славим', 'славою', 'славу', 'слово', 'смерти', 'смертию', 'смерть', 'смирение',
        'со', 'собор', 'согрешихом', 'содела', 'сотвори', 'спасе', 'спасение', 'спаси', 'спаситель', 'спасл',
        'среди', 'страх', 'суд', 'суть', 'сущим', 'сын', 'сына', 'сыне', 'сыну', 'ся',
        'тайна', 'твой', 'твоя', 'твое', 'твоего', 'твоей', 'твоем', 'твои', 'твоих', 'творец',
        'тебе', 'тело', 'тем', 'ти', 'тобою', 'той', 'трисвятое', 'троица', 'троице', 'ты',
        'тя', 'убо', 'ум', 'упокой', 'услыши', 'уста', 'утешитель', 'хвала', 'хвалите', 'херувими',
        'хлеб', 'христа', 'христе', 'христос', 'христу', 'царствие', 'царство', 'царю', 'царь', 'церковь',
        'чаша', 'человек', 'человеколюбче', 'человеческий', 'честный', 'чистая', 'что', 'чудо', 'яко',
        'бже', 'гди', 'стый', 'блаже', 'везде', 'сый', 'исполняяй', 'сокровище', 'благих', 'подателю',
        'вселися', 'очисти', 'скверны', 'утешителю', 'душе', 'истины', 'воскреснет', 'расточатся',
        'врази', 'бежат', 'его', 'ненавидящии', 'исчезает', 'дым', 'тает', 'воск', 'огня',
        'грешницы', 'погибнут', 'праведницы', 'возвеселятся', 'возрадуются', 'пред', 'богом',
        'веселии', 'пасха', 'священная', 'явися', 'двери', 'райския', 'отверзошася', 'братие',
        'радостию', 'простим', 'воскресением', 'возопиим', 'отцу', 'отца',
    ),
}

_ARA_SKEL_MAP = str.maketrans({
    'أ': 'ا', 'إ': 'ا', 'آ': 'ا', 'ٱ': 'ا',
    'ى': 'ي',
})

_ARA_CONFUSABLE_GROUPS: tuple[str, ...] = (
    'بتثنيىئ',
    'حخج',
    'دذرزن',
    'سشصض',
    'طظ',
    'عغ',
    'فقموؤكه',
    'هةت',
    'اأإآٱل',
    'وؤذ',
)

_CYR_SKEL_MAP = str.maketrans({
    'і': 'и', 'ї': 'и', 'ѵ': 'и',
    'ѣ': 'е', 'є': 'е', 'ё': 'е',
    'ѡ': 'о', 'ѿ': 'от',
    'ѧ': 'я', 'ѩ': 'я',
    'ѫ': 'у', 'ѭ': 'ю', 'ꙋ': 'у',
    'ѳ': 'ф', 'ѕ': 'з', 'ґ': 'г',
})

_LIT_INDEX_CACHE: dict[str, tuple[dict[str, str], dict[int, list[str]]]] = {}


def _arabic_graphemes(text: str) -> list[str]:
    """Splits an Arabic word into `(base_letter + attached_combining_marks)` grapheme clusters (ignoring tatweel)."""
    out: list[str] = []
    for ch in text:
        if ch == '\u0640':
            continue
        cat = unicodedata.category(ch)
        if cat.startswith('M') and out:
            out[-1] += ch
        elif scripts._is_arabic_char(ch) or cat.startswith('L'):
            out.append(ch)
    return out


def _ara_skeleton(text: str) -> str:
    """Normalized unvocalized Arabic consonant/mater-lectionis skeleton for lexicon lookup."""
    norm = scripts.normalize_arabic_text(text).replace('\u0640', '')
    lets = [ch for ch in unicodedata.normalize('NFD', norm) if unicodedata.category(ch).startswith('L') and scripts._is_arabic_char(ch)]
    return ''.join(lets).translate(_ARA_SKEL_MAP)


def _ara_char_compat(a: str, b: str) -> bool:
    if a == b:
        return True
    return any((a in grp and b in grp) for grp in _ARA_CONFUSABLE_GROUPS)


def _non_eng_skeleton(text: str, lang_key: str) -> str:
    if lang_key == 'ara':
        return _ara_skeleton(text)
    s = unicodedata.normalize('NFC', text).lower().replace('ѹ', 'у').replace('й', '\ue001')
    decomp = unicodedata.normalize('NFD', s)
    lets: list[str] = []
    for ch in decomp:
        if ch == '\ue001':
            lets.append('й')
        elif unicodedata.category(ch).startswith('L'):
            lets.append(ch)
    out = ''.join(lets)
    if lang_key == 'grc':
        return out.replace('ς', 'σ')
    if lang_key == 'rus':
        out = out.translate(_CYR_SKEL_MAP)
        if len(out) >= 2 and out.endswith('ъ'):
            out = out[:-1]
    return out


def _liturgical_index(lang_code: str) -> tuple[dict[str, str], dict[int, list[str]]]:
    code = scripts.LANGUAGE_ALIASES.get(lang_code.lower(), lang_code.lower())
    lkey = 'ara' if code == 'ara' else ('grc' if code in ('grc', 'ell') else ('rus' if code in ('rus', 'chu', 'ukr', 'bul', 'srp') else ''))
    if not lkey:
        return {}, {}
    cached = _LIT_INDEX_CACHE.get(lkey)
    if cached is not None:
        return cached
    with _OCR_CACHE_LOCK:
        cached = _LIT_INDEX_CACHE.get(lkey)
        if cached is not None:
            return cached
        skel_map: dict[str, str] = {}
        by_len: dict[int, list[str]] = {}
        for w in _LITURGICAL_VOCAB_RAW[lkey]:
            sk = _non_eng_skeleton(w, lkey)
            if sk and sk not in skel_map:
                skel_map[sk] = w
                by_len.setdefault(len(sk), []).append(sk)
        _LIT_INDEX_CACHE[lkey] = (skel_map, by_len)
        return skel_map, by_len


def _transfer_arabic_harakat(orig_core: str, canon_word: str) -> str:
    """Applies `canon_word` base letters (including canonical hamza/madda) while preserving compatible
    combining harakat marks from `orig_core` when grapheme counts match 1-to-1."""
    orig_gs = _arabic_graphemes(orig_core)
    canon_gs = _arabic_graphemes(canon_word)
    if len(orig_gs) != len(canon_gs):
        return canon_word
    rebuilt: list[str] = []
    for og, cg in zip(orig_gs, canon_gs):
        c_base = cg[0]
        c_marks = cg[1:]
        o_marks = ''.join(
            m for m in og[1:]
            if unicodedata.category(m).startswith('M') and ord(m) not in (0x0653, 0x0654, 0x0655)
        )
        if c_base == 'آ':
            rebuilt.append(c_base)
        else:
            rebuilt.append(c_base + (c_marks if c_marks else o_marks))
    return unicodedata.normalize('NFC', ''.join(rebuilt))


def _mend_arabic_word(tok: str, sure: float, extra_vocab: dict[str, str] | None = None) -> tuple[str, bool]:
    """Conservative Arabic single-word harakat/rasm typo mender.

    Returns `(mended_token, is_known_liturgical)`. Never modifies words already present in the vocabulary
    or high-confidence (>=78) OOV words (except orthographically impossible `ؤْ -> وْ`).
    """
    if not tok or not scripts.is_abjad_text(tok):
        return tok, False
    if 'ؤ\u0652' in tok:
        tok = tok.replace('ؤ\u0652', 'و\u0652')
    punct_chars = STOPS + '\'"‘’“”()[]'
    i0 = 0
    while i0 < len(tok) and tok[i0] in punct_chars:
        i0 += 1
    i1 = len(tok)
    while i1 > i0 and tok[i1 - 1] in punct_chars:
        i1 -= 1
    lead, core, trail = tok[:i0], tok[i0:i1], tok[i1:]
    skel = _ara_skeleton(core)
    if not skel:
        return tok, False
    ara_map, by_len = _liturgical_index('ara')
    if skel in ara_map or (extra_vocab and skel in extra_vocab):
        canon_k = ara_map.get(skel) or (extra_vocab or {}).get(skel, '')
        if canon_k and 'ؤ' in core and 'ؤ' not in canon_k:
            core = _transfer_arabic_harakat(core, canon_k)
        return lead + core + trail, True

    if 'ؤ' in skel:
        sk_w = skel.replace('ؤ', 'و')
        if sk_w in ara_map:
            return lead + _transfer_arabic_harakat(core, ara_map[sk_w]) + trail, True

    if skel.startswith('لل') and len(skel) >= 4:
        sk_al = 'ال' + skel[2:]
        if sk_al in ara_map:
            return lead + _transfer_arabic_harakat(core, ara_map[sk_al]) + trail, True

    if sure >= 78.0 or len(skel) < 3:
        return lead + core + trail, False

    n = len(skel)
    lens_check = (n,) if n == 3 else (n, n - 1, n + 1)
    d1_compat: list[str] = []
    d1_any: list[str] = []
    pool_extra = list(extra_vocab.keys()) if extra_vocab else []
    for ln in lens_check:
        if ln < 3:
            continue
        for cand_sk in itertools.chain(by_len.get(ln, ()), (k for k in pool_extra if len(k) == ln and k not in ara_map)):
            if _edit_dist(skel, cand_sk, 1) == 1:
                d1_any.append(cand_sk)
                if ln == n:
                    diffs = [(a, b) for a, b in zip(skel, cand_sk) if a != b]
                    if len(diffs) == 1 and _ara_char_compat(diffs[0][0], diffs[0][1]):
                        d1_compat.append(cand_sk)
                else:
                    d1_compat.append(cand_sk)

    chosen_sk: str | None = None
    if len(d1_compat) == 1:
        chosen_sk = d1_compat[0]
    elif len(d1_compat) > 1:
        same_len_c = [c for c in d1_compat if len(c) == n]
        if len(same_len_c) == 1:
            chosen_sk = same_len_c[0]
    elif len(d1_any) == 1 and sure < 55.0 and n >= 4:
        chosen_sk = d1_any[0]

    if chosen_sk is None and sure < 66.0 and n >= 4:
        d2_rasm: list[str] = []
        for cand_sk in by_len.get(n, ()):
            diffs = [(a, b) for a, b in zip(skel, cand_sk) if a != b]
            if len(diffs) == 2 and all(_ara_char_compat(a, b) for a, b in diffs):
                d2_rasm.append(cand_sk)
        if len(d2_rasm) == 1:
            chosen_sk = d2_rasm[0]

    if chosen_sk is not None:
        canon = ara_map.get(chosen_sk) or (extra_vocab or {}).get(chosen_sk, chosen_sk)
        return lead + _transfer_arabic_harakat(core, canon) + trail, True
    return lead + core + trail, False


def _mend_non_eng_word(tok: str, sure: float, lang_code: str, extra_vocab: dict[str, str] | None = None) -> str:
    """Conservative edit-distance=1 single-word OCR typo mender for Greek and Cyrillic/Slavonic."""
    code = scripts.LANGUAGE_ALIASES.get(lang_code.lower(), lang_code.lower())
    if code == 'ara':
        return _mend_arabic_word(tok, sure, extra_vocab=extra_vocab)[0]
    if code not in ('grc', 'ell', 'rus', 'chu', 'ukr', 'bul', 'srp'):
        return tok
    lkey = 'grc' if code in ('grc', 'ell') else 'rus'
    vmap, by_len = _liturgical_index(code)
    if not vmap and not extra_vocab:
        return tok
    punct_chars = STOPS + '\'"‘’“”()[]'
    i0 = 0
    while i0 < len(tok) and tok[i0] in punct_chars:
        i0 += 1
    i1 = len(tok)
    while i1 > i0 and tok[i1 - 1] in punct_chars:
        i1 -= 1
    lead, core, trail = tok[:i0], tok[i0:i1], tok[i1:]
    sk = _non_eng_skeleton(core, lkey)
    if len(sk) < 4 or sk in vmap or (extra_vocab and sk in extra_vocab) or sure >= 72.0:
        return tok
    hits: list[str] = []
    n = len(sk)
    pool_ex = [k for k in (extra_vocab or ()) if abs(len(k) - n) <= 1 and k not in vmap]
    for ln in (n, n + 1, n - 1):
        if ln < 4:
            continue
        for cand_sk in itertools.chain(by_len.get(ln, ()), (k for k in pool_ex if len(k) == ln)):
            if _edit_dist(sk, cand_sk, 1) == 1:
                hits.append(cand_sk)
    if len(hits) != 1:
        same_l = [h for h in hits if len(h) == n]
        if len(same_l) == 1:
            hits = same_l
        else:
            return tok
    canon = (extra_vocab or {}).get(hits[0]) or vmap.get(hits[0], '')
    if not canon:
        return tok
    if core[:1].isupper():
        canon = canon[:1].upper() + canon[1:]
    return lead + canon + trail


_NE_SHORT_WORDS = frozenset({
    'во', 'из', 'на', 'по', 'со', 'от', 'за', 'ко', 'не', 'ни', 'же', 'бо', 'да', 'ты', 'мы', 'вы',
    'ек', 'ен', 'ει', 'εκ', 'εν', 'οσ', 'το', 'τα', 'τη', 'τω', 'οι', 'αι',
})


def _split_merged_non_eng_tokens(
    words: list[tuple[str, float, float, float]],
    lang_code: str,
    extra_vocab: dict[str, str] | None = None,
) -> list[tuple[str, float, float, float]]:
    """Splits touching two-word Greek/Cyrillic OCR tokens (e.g. 'Ἁγίωάνάπαυσον', 'ἀνάπαυσδριστέ')
    using universal Greek interior breathing-mark boundaries (`U+0313`/`U+0314` on non-initial vowels)
    and exact+1-edit compound matching against the liturgical + intra-page vocabulary."""
    code = scripts.LANGUAGE_ALIASES.get(lang_code.lower(), lang_code.lower())
    if code not in ('grc', 'ell', 'rus', 'chu') or not words:
        return words
    lkey = 'grc' if code in ('grc', 'ell') else 'rus'
    vmap, _ = _liturgical_index(code)
    combined_vocab = dict(vmap)
    page_only_vocab: dict[str, str] = dict(extra_vocab) if extra_vocab else {}
    if extra_vocab:
        combined_vocab.update(extra_vocab)
    for t_w, _, _, su_w in words:
        sk_w = _non_eng_skeleton(t_w, lkey)
        if 3 <= len(sk_w) <= 12 and su_w >= 72.0:
            clean_tw = t_w.strip(STOPS + '\'"‘’“”()[]')
            if sk_w not in page_only_vocab:
                page_only_vocab[sk_w] = clean_tw
            if sk_w not in combined_vocab:
                combined_vocab[sk_w] = clean_tw

    def _pick_unique_hit(sk_part: str, hits: list[str], is_left: bool) -> str | None:
        if not hits:
            return None
        cands = [h for h in hits if h in page_only_vocab] or list(hits)
        if len(cands) > 1:
            if is_left:
                pref = [h for h in cands if h.startswith(sk_part)]
                if pref:
                    cands = pref
            elif len(sk_part) >= 4:
                suf = [h for h in cands if h.endswith(sk_part[1:])]
                if suf:
                    cands = suf
        scored = sorted((_edit_dist(sk_part, h, 2), h) for h in cands)
        if len(scored) == 1 or scored[0][0] < scored[1][0]:
            return scored[0][1]
        return None

    out: list[tuple[str, float, float, float]] = []
    for tok, left, right, sure in words:
        sk_full = _non_eng_skeleton(tok, lkey)
        if len(sk_full) < 6 or sk_full in combined_vocab or any(c in JOINS for c in tok):
            out.append((_mend_non_eng_word(tok, sure, code, combined_vocab), left, right, sure))
            continue

        chars: list[str] = []
        for ch in unicodedata.normalize('NFC', tok):
            if unicodedata.category(ch).startswith('M') and chars:
                chars[-1] += ch
            else:
                chars.append(ch)

        split_pair: tuple[str, str] | None = None
        if len(chars) >= 5 and combined_vocab:
            best_sp: tuple[int, str, str] | None = None
            for ci in range(2, len(chars) - 1):
                l_raw = ''.join(chars[:ci])
                r_raw = ''.join(chars[ci:])
                l_sk = _non_eng_skeleton(l_raw, lkey)
                r_sk = _non_eng_skeleton(r_raw, lkey)
                if not l_sk or not r_sk:
                    continue
                both_long = (len(l_sk) >= 3 and len(r_sk) >= 3)
                short_ok = (len(l_sk) >= 3 and r_sk in _NE_SHORT_WORDS) or (l_sk in _NE_SHORT_WORDS and len(r_sk) >= 3)
                if (both_long or short_ok) and l_sk in combined_vocab and r_sk in combined_vocab:
                    best_sp = (0, l_raw, r_raw)
                    break
            if best_sp is None and len(chars) >= 8:
              for ci in range(3, len(chars) - 2):
                l_raw = ''.join(chars[:ci])
                r_raw = ''.join(chars[ci:])
                l_sk = _non_eng_skeleton(l_raw, lkey)
                r_sk = _non_eng_skeleton(r_raw, lkey)
                if len(l_sk) < 3 or len(r_sk) < 3:
                    continue
                # Three-word peel: exact known right word (>=5 letters) attached to a >=8-letter compound left prefix
                if r_sk in combined_vocab and len(r_sk) >= 5 and len(l_sk) >= 8:
                    cand = (1, l_raw, r_raw)
                    if best_sp is None or cand[0] < best_sp[0]:
                        best_sp = cand
                if len(l_sk) >= 5 or len(r_sk) >= 5:
                    l_pool = [
                        k for k in combined_vocab
                        if len(k) >= 4 and abs(len(k) - len(l_sk)) <= 2
                        and _edit_dist(l_sk, k, 2) <= (1 if len(l_sk) < 6 else 2)
                        and k[:3] == l_sk[:3]
                    ]
                    r_pool = [
                        k for k in combined_vocab
                        if len(k) >= 4 and abs(len(k) - len(r_sk)) <= 2
                        and _edit_dist(r_sk, k, 2) <= (1 if len(r_sk) < 6 else 2)
                        and k[-3:] == r_sk[-3:]
                    ]
                    l_win = _pick_unique_hit(l_sk, l_pool, is_left=True)
                    r_win = _pick_unique_hit(r_sk, r_pool, is_left=False)
                    if l_sk in combined_vocab and r_win is not None:
                        d_r = _edit_dist(r_sk, r_win, 2)
                        cand = (d_r, l_raw, combined_vocab[r_win])
                        if best_sp is None or cand[0] < best_sp[0]:
                            best_sp = cand
                    elif r_sk in combined_vocab and l_win is not None:
                        d_l = _edit_dist(l_sk, l_win, 2)
                        cand = (d_l, combined_vocab[l_win], r_raw)
                        if best_sp is None or cand[0] < best_sp[0]:
                            best_sp = cand
                    elif l_win is not None and r_win is not None:
                        tot_d = _edit_dist(l_sk, l_win, 2) + _edit_dist(r_sk, r_win, 2)
                        if tot_d <= 3:
                            cand = (tot_d, combined_vocab[l_win], combined_vocab[r_win])
                            if best_sp is None or cand[0] < best_sp[0]:
                                best_sp = cand
            if best_sp is not None:
                trail_p = ''
                k_tr = len(tok)
                while k_tr > 0 and tok[k_tr - 1] in STOPS:
                    trail_p = tok[k_tr - 1] + trail_p
                    k_tr -= 1
                p1_s, p2_s = best_sp[1], best_sp[2]
                if trail_p and not p2_s.endswith(trail_p):
                    p2_s = p2_s.rstrip(STOPS) + trail_p
                split_pair = (p1_s, p2_s)

        if split_pair is None and lkey == 'grc' and len(chars) >= 6:
            for ci in range(3, len(chars) - 2):
                nfd_c = unicodedata.normalize('NFD', chars[ci])
                base_c = nfd_c[0].lower()
                if base_c != 'ρ' and ('\u0313' in nfd_c or '\u0314' in nfd_c):
                    p1_raw = ''.join(chars[:ci])
                    p2_raw = ''.join(chars[ci:])
                    p1_m = _mend_non_eng_word(p1_raw, min(sure, 55.0), code, combined_vocab)
                    p2_m = _mend_non_eng_word(p2_raw, min(sure, 55.0), code, combined_vocab)
                    if len(_non_eng_skeleton(p1_m, lkey)) >= 3 and len(_non_eng_skeleton(p2_m, lkey)) >= 3:
                        split_pair = (p1_m, p2_m)
                        break

        if split_pair is not None:
            p1, p2 = split_pair
            tot_l = max(1, len(p1) + len(p2))
            mid_x = float(left) + (float(right) - float(left)) * (len(p1) / tot_l)
            sub_res = _split_merged_non_eng_tokens([(p1, float(left), mid_x - 0.5, sure), (p2, mid_x + 0.5, float(right), sure)], code, combined_vocab)
            out.extend(sub_res)
        else:
            out.append((_mend_non_eng_word(tok, sure, code, combined_vocab), left, right, sure))
    return out


def _grapheme_visual_weight_ara(g: str, prev_base: str = '') -> float:
    base = g[0]
    if prev_base == 'ل' and base in 'اآأإٱ':
        return 0.30
    if base in 'الآأإٱ':
        return 0.62
    if base in 'سشصضطظك':
        return 1.35
    if base in 'حخجعغفقبتثيمونهىة':
        return 1.05
    return 0.90


def _partition_arabic_word(word: str, core_ws: list[int], left_tats: list[bool] | None = None) -> list[str]:
    """Re-partitions a virtually rejoined Arabic word across `k = len(core_ws)` LTR syllable clusters
    using cumulative grapheme visual widths + universal Arabic phonological syllable-onset constraints
    (no syllable starts with sukun `ْ`, bare long-vowel `ا`, `ة`, or inside the `ال` definite article)."""
    k = len(core_ws)
    if k <= 1:
        return [word]
    trail_punct = ''
    core_w = word
    while core_w and core_w[-1] in STOPS:
        trail_punct = core_w[-1] + trail_punct
        core_w = core_w[:-1]
    gs = _arabic_graphemes(core_w)
    m = len(gs)
    if m <= k:
        parts = list(gs) + [''] * (k - m)
        if trail_punct and parts:
            last_ne = max((i for i in range(k) if parts[i]), default=k - 1)
            parts[last_ne] += trail_punct
        return parts[:k]

    g_weights = [_grapheme_visual_weight_ara(g, gs[i - 1][0] if i > 0 else '') for i, g in enumerate(gs)]
    tot_gw = sum(g_weights)
    tot_cw = max(1.0, float(sum(core_ws)))
    target_cum = [float(v) / tot_cw * tot_gw for v in np.cumsum(core_ws)[:-1]]
    g_cum = [0.0]
    for gw in g_weights:
        g_cum.append(g_cum[-1] + gw)

    bases = ''.join(_ara_skeleton(g[0]) or g[0] for g in gs)
    has_any_vowel = any(any(ord(ch) in (0x064E, 0x064F, 0x0650) for ch in g[1:]) for g in gs)
    _non_left_conn = set('اأإآٱدذرؤزوةى')

    def cut_penalty(cut_idx: int, step_idx: int) -> float:
        if left_tats is not None and step_idx < len(left_tats) and left_tats[step_idx]:
            if gs[cut_idx - 1][0] in _non_left_conn:
                return 60.0
        if cut_idx == 1 and len(bases) >= 3 and bases[:2] == 'ال':
            return 50.0
        if cut_idx in (1, 2) and len(bases) >= 4 and bases[0] in 'بوفك' and bases[1:3] == 'ال':
            return 50.0
        if cut_idx == 3 and len(bases) >= 5 and bases[:2] == 'ال' and gs[2][0] in 'اأإآٱ' and bases[4] in 'اوي':
            return 35.0
        nxt_g = gs[cut_idx]
        nxt_b = nxt_g[0]
        nxt_marks = nxt_g[1:]
        if '\u0652' in nxt_marks:
            return 45.0
        if nxt_b in ('ا', 'ى', 'ة'):
            return 40.0
        if has_any_vowel and nxt_b in ('و', 'ي') and not any(ord(ch) in (0x064E, 0x064F, 0x0650, 0x0651) for ch in nxt_marks):
            return 12.0
        return 0.0

    best_cost = 1e18
    best_cuts: tuple[int, ...] = tuple(range(1, k))

    def search(step: int, prev_cut: int, cur_cuts: list[int], cur_cost: float) -> None:
        nonlocal best_cost, best_cuts
        if cur_cost >= best_cost:
            return
        if step == k - 1:
            best_cost = cur_cost
            best_cuts = tuple(cur_cuts)
            return
        rem_slots = (k - 1) - step
        for cut in range(prev_cut + 1, m - rem_slots + 1):
            err = (g_cum[cut] - target_cum[step]) ** 2
            if step == 0 and bases[:cut] in ('ال', 'بال', 'وال', 'فال', 'كال', 'لل'):
                err *= 0.45
            cost = cur_cost + err + cut_penalty(cut, step)
            search(step + 1, cut, cur_cuts + [cut], cost)

    search(0, 0, [], 0.0)
    cuts = (0,) + best_cuts + (m,)
    syls = [''.join(gs[cuts[i]:cuts[i + 1]]) for i in range(k)]
    if trail_punct and syls:
        syls[-1] += trail_punct
    return syls


def _soften_arabic_harakat(crop: np.ndarray, y_base: int, h_b: float) -> np.ndarray:
    """Softens detached micro-harakat (fatha, kasra, sukun, damma, shadda, tanwin) sitting outside the
    consonant spine while preserving compact i'jam consonant dots so Tesseract can verify base consonants."""
    if crop.size == 0:
        return crop
    thr_otsu, _ = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = int(min(198, max(145, float(thr_otsu) + 10.0)))
    inv = (crop < thr).astype(np.uint8)
    cnt, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    out = crop.copy()
    max_mark_area = max(72, int(round(0.044 * h_b * h_b)))
    for k in range(1, cnt):
        x, y, w, h, area = (int(v) for v in stats[k])
        if area > max_mark_area or h > 0.34 * h_b:
            continue
        asp = w / max(1.0, float(h))
        is_diag = (asp >= 1.42 and h <= 0.22 * h_b and (y + h <= y_base - 0.12 * h_b or y >= y_base + 0.14 * h_b))
        is_high = (y + h <= y_base - 0.42 * h_b and w <= 0.36 * h_b and h <= 0.28 * h_b)
        is_low = (y >= y_base + 0.30 * h_b and asp >= 1.35 and h <= 0.22 * h_b)
        if is_diag or is_high or is_low:
            out[lab == k] = 255
    return out


def _scrub_melisma_underlines(src: np.ndarray, b0: float, b1: float, is_ara: bool = False, y_base: int | None = None) -> np.ndarray:
    """Severs and erases long flat baseline melisma extender lines (`_______`), even when touching letters."""
    if src.size == 0:
        return src
    h_b = max(1.0, b1 - b0)
    out = _no_held(src, b0, b1) if HELD else src.copy()
    H, W = out.shape[:2]
    thr_otsu, _ = cv2.threshold(out, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = int(min(200, max(140, float(thr_otsu) + 12.0)))
    ink = (out < thr).astype(np.uint8)
    min_run = max(18, int(round((1.55 if is_ara else 1.10) * h_b)))
    horiz = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, min_run), np.uint8))
    cnt, _, stats, _ = cv2.connectedComponentsWithStats(horiz, connectivity=8)
    if cnt <= 1:
        return out
    if out is src:
        out = src.copy()
    for k in range(1, cnt):
        lx, ly, lw, lh, _ = (int(v) for v in stats[k])
        if lh > max(5, int(round(0.20 * h_b))):
            continue
        ym = ly + 0.5 * lh
        if is_ara and y_base is not None and abs(ym - y_base) <= max(4.0, 0.12 * h_b) and lw < 2.2 * h_b:
            continue
        if ym < b0 + 0.48 * h_b:
            continue
        over = ink[max(0, ly - int(round(0.45 * h_b))):max(0, ly - 1), lx:lx + lw]
        if over.size == 0 or float(over.any(axis=0).mean()) <= 0.22:
            out[max(0, ly - 2):min(H, ly + lh + 3), lx:lx + lw] = 255
    return out


def _read_spaced_strip_arabic(
    clean_src: np.ndarray,
    letter_mask: np.ndarray,
    clusters: list[tuple[int, int]],
    dash_boxes: list[tuple[int, int]],
    b0: float,
    b1: float,
    first: float,
    tall: int,
    folder: str,
    name: str,
    files: str | None,
    extra_vocab: dict[str, str] | None = None,
) -> list[tuple[str, float, float, float]]:
    """Virtually rejoins tatweel-split / hyphen-bridged LTR Arabic syllable clusters into natural RTL cursive
    words, runs multi-pass (`1.0x`, `1.6x` bicubic, and lazy `1.5x` harakat-softened) per-slot voting + rasm
    lexicon verification, and re-partitions each recognized Arabic word across its exact note x-clusters."""
    H, W = clean_src.shape[:2]
    h_b = max(1.0, b1 - b0)
    row_proj = letter_mask.sum(axis=1).astype(np.float32)
    b0_i, b1_i = max(0, int(b0)), min(H, int(b1) + 1)
    y_base = b0_i + int(np.argmax(row_proj[b0_i:b1_i])) if b1_i > b0_i else H // 2
    clean_src = _scrub_melisma_underlines(clean_src, b0, b1, is_ara=True, y_base=y_base)

    t_lo, t_hi = max(0, y_base - 5), min(H, y_base + 6)
    max_tat_th = max(7, int(round(0.19 * h_b)))

    def trim_tatweel(cx0: int, cx1: int, trim_left: bool, trim_right: bool) -> tuple[int, int, bool, bool, int]:
        sub_m = letter_mask[:, cx0:cx1]
        cw = cx1 - cx0

        def is_tat_col(c: int) -> bool:
            col = sub_m[:, c]
            tot = int(col.sum())
            return 0 < tot <= max_tat_th and int(col[t_lo:t_hi].sum()) == tot

        l_tat = 0
        while l_tat < cw - 4 and is_tat_col(l_tat):
            l_tat += 1
        r_tat = 0
        while r_tat < cw - 4 - l_tat and is_tat_col(cw - 1 - r_tat):
            r_tat += 1
        tx0 = cx0 + (max(0, l_tat - 2) if (trim_left and l_tat >= 3) else 0)
        tx1 = cx1 - (max(0, r_tat - 2) if (trim_right and r_tat >= 3) else 0)
        core_w = max(4, (cx1 - r_tat) - (cx0 + l_tat))
        return tx0, tx1, l_tat >= 3, r_tat >= 3, core_w

    groups: list[list[int]] = []
    for idx in range(len(clusters)):
        if not groups:
            groups.append([idx])
            continue
        px0, px1 = clusters[idx - 1]
        cx0, cx1 = clusters[idx]
        has_dash = any(px1 - 4 <= 0.5 * (d0 + d1) <= cx0 + 4 for d0, d1 in dash_boxes)
        _, _, prev_l_tat, _, _ = trim_tatweel(px0, px1, False, False)
        _, _, _, cur_r_tat, _ = trim_tatweel(cx0, cx1, False, False)
        if has_dash or (prev_l_tat and cur_r_tat and (cx0 - px1) <= 4.2 * h_b):
            groups[-1].append(idx)
        else:
            groups.append([idx])

    lead_d = next(((d0, d1) for d0, d1 in dash_boxes if d1 <= clusters[0][0] + 4), None)
    trail_d = next(((d0, d1) for d0, d1 in reversed(dash_boxes) if d0 >= clusters[-1][1] - 4), None)

    def build_group_img(src_img: np.ndarray, grp_idx: int, grp: list[int]) -> tuple[np.ndarray, list[int], list[bool]]:
        is_first_g = (grp_idx == 0)
        is_last_g = (grp_idx == len(groups) - 1)
        if len(grp) == 1:
            c0, c1 = clusters[grp[0]]
            tx0, tx1, has_l, _, cw = trim_tatweel(
                c0, c1,
                trim_left=(is_last_g and trail_d is not None),
                trim_right=(is_first_g and lead_d is not None),
            )
            p0 = max(0, tx0 - (1 if (is_last_g and trail_d is not None) else 4))
            p1 = min(W, tx1 + (1 if (is_first_g and lead_d is not None) else 4))
            return src_img[:, p0:p1], [cw], [has_l]

        pieces: list[tuple[np.ndarray, bool, bool]] = []
        core_ws: list[int] = []
        left_tats: list[bool] = []
        k_len = len(grp)
        for pos, ci in enumerate(grp):
            c0, c1 = clusters[ci]
            trim_l = (pos < k_len - 1) or (pos == k_len - 1 and is_last_g and trail_d is not None)
            trim_r = (pos > 0) or (pos == 0 and is_first_g and lead_d is not None)
            tx0, tx1, has_l, has_r, cw = trim_tatweel(c0, c1, trim_left=trim_l, trim_right=trim_r)
            core_ws.append(cw)
            left_tats.append(has_l)
            if pos == 0 and not (is_first_g and lead_d is not None):
                tx1 = min(W, c1 + 3)
            if pos == k_len - 1 and not (is_last_g and trail_d is not None):
                tx0 = max(0, c0 - 3)
            pieces.append((src_img[:, tx0:max(tx0 + 1, tx1)], has_l, has_r))

        rtl_pieces = list(reversed(pieces))
        canvas = rtl_pieces[0][0].copy()
        for idx_r in range(1, len(rtl_pieces)):
            nxt_img, nxt_has_l, _ = rtl_pieces[idx_r]
            _, _, prv_has_r = rtl_pieces[idx_r - 1]
            if prv_has_r and nxt_has_l and canvas.shape[1] >= 2 and nxt_img.shape[1] >= 2:
                mid_col = np.minimum(canvas[:, -1:], nxt_img[:, :1])
                canvas = np.hstack([canvas[:, :-1], mid_col, nxt_img[:, 1:]])
            else:
                gap = np.full((H, 2), 255, dtype=np.uint8)
                canvas = np.hstack([canvas, gap, nxt_img])
        return canvas, core_ws, left_tats

    base_scale = max(1.0, 32.0 / h_b) if h_b < 28.0 else 1.0
    group_core_ws: list[list[int]] = []
    group_left_tats: list[list[bool]] = []
    for gi, grp in enumerate(groups):
        _, cws, ltats = build_group_img(clean_src, gi, grp)
        group_core_ws.append(cws)
        group_left_tats.append(ltats)

    def run_strip_pass(src_img: np.ndarray, scale_f: float, tag_suf: str) -> list[tuple[str, float]]:
        H_sc = max(1, int(round(H * scale_f)))
        spacer_w = max(52, int(round(74.0 * scale_f)))
        spacer = np.full((H_sc, spacer_w), 255, dtype=np.uint8)
        edge_x = max(24, int(round(36.0 * scale_f)))
        edge_y = max(20, int(round(28.0 * scale_f)))
        strips_p: list[np.ndarray] = []
        slots_p: list[tuple[int, int]] = []
        cur_x = edge_x
        for gi, grp in enumerate(groups):
            if gi > 0:
                strips_p.append(spacer)
                cur_x += spacer_w
            g_crop, _, _ = build_group_img(src_img, gi, grp)
            sc_g = g_crop if scale_f == 1.0 else _resize_scaled(g_crop, scale_f)
            if sc_g.shape[0] < H_sc:
                sc_g = np.vstack([sc_g, np.full((H_sc - sc_g.shape[0], sc_g.shape[1]), 255, dtype=np.uint8)])
            elif sc_g.shape[0] > H_sc:
                sc_g = sc_g[:H_sc, :]
            sw = sc_g.shape[1]
            slots_p.append((cur_x, cur_x + sw))
            strips_p.append(sc_g)
            cur_x += sw
        if not strips_p:
            return [('', 0.0)] * len(groups)
        stitched_p = cv2.copyMakeBorder(np.hstack(strips_p), edge_y, edge_y, edge_x, edge_x, cv2.BORDER_CONSTANT, value=255)
        raw_toks = _line(stitched_p, folder, f'{name}_{tag_suf}', files, lang='ara')
        per_slot: list[list[tuple[str, int, float]]] = [[] for _ in groups]
        for txt, lx, rx, su in raw_toks:
            cleaned_t = txt.strip('[]|"\'“”‘’ ')
            if any(c.isdigit() for c in cleaned_t):
                cleaned_t = ''.join(c for c in cleaned_t if not c.isdigit())
            if not scripts.is_abjad_text(cleaned_t):
                continue
            mid = 0.5 * (lx + rx)
            best_gi = min(
                range(len(slots_p)),
                key=lambda i: 0.0 if slots_p[i][0] <= mid <= slots_p[i][1] else min(abs(mid - slots_p[i][0]), abs(mid - slots_p[i][1])),
            )
            per_slot[best_gi].append((cleaned_t, lx, float(su)))
        slot_out: list[tuple[str, float]] = []
        for items in per_slot:
            if not items:
                slot_out.append(('', 0.0))
            elif len(items) == 1:
                slot_out.append((items[0][0], items[0][2]))
            else:
                items_rtl = sorted(items, key=lambda it: -it[1])
                joined_t = ''.join(it[0] for it in items_rtl)
                avg_su = sum(it[2] for it in items_rtl) / len(items_rtl)
                slot_out.append((joined_t, avg_su))
        return slot_out

    ara_map, _ = _liturgical_index('ara')
    if _ocr_workers() > 1:
        with ThreadPoolExecutor(max_workers=2) as _ara_ex:
            _f1 = _ara_ex.submit(run_strip_pass, clean_src, base_scale, 'a1')
            _f2 = _ara_ex.submit(run_strip_pass, clean_src, round(base_scale * 1.6, 2), 'a2')
            p1 = _f1.result()
            p2 = _f2.result()
    else:
        p1 = run_strip_pass(clean_src, base_scale, 'a1')
        p2 = run_strip_pass(clean_src, round(base_scale * 1.6, 2), 'a2')
    need_soft = any(
        not t1 or su1 < 68.0 or (_ara_skeleton(t1) not in ara_map and _ara_skeleton(t2) not in ara_map)
        for (t1, su1), (t2, _) in zip(p1, p2)
    )
    passes: list[tuple[list[tuple[str, float]], bool]] = [(p1, False), (p2, False)]
    if need_soft:
        soft_src = _soften_arabic_harakat(clean_src, y_base, h_b)
        p3 = run_strip_pass(soft_src, round(base_scale * 1.5, 2), 'a3')
        if any(not p1[i][0] and not p2[i][0] and not p3[i][0] for i in range(len(groups))):
            clahe_src = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(clean_src)
            p4 = run_strip_pass(clahe_src, round(base_scale * 1.6, 2), 'a4')
            passes.append((p4, False))
        passes.append((p3, True))

    out_tokens: list[tuple[str, float, float, float]] = []
    if lead_d is not None:
        out_tokens.append(('-', float(first + lead_d[0]), float(first + lead_d[1]), 92.0))

    for gi, grp in enumerate(groups):
        cands: list[tuple[float, str, float, str]] = []
        skel_votes: dict[str, int] = {}
        vocalized_by_skel: dict[str, tuple[str, float]] = {}
        raw_cands: list[tuple[str, float, bool]] = []
        for p_list, is_soft in passes:
            raw_t, su = p_list[gi]
            if not raw_t:
                continue
            mended_t, is_known = _mend_arabic_word(raw_t, su, extra_vocab=extra_vocab)
            sk = _ara_skeleton(mended_t)
            if not sk:
                continue
            skel_votes[sk] = skel_votes.get(sk, 0) + 1
            has_har = any(unicodedata.category(c).startswith('M') for c in mended_t)
            if has_har and not is_soft:
                if su >= vocalized_by_skel.get(sk, ('', -1.0))[1]:
                    vocalized_by_skel[sk] = (mended_t, su)
            raw_cands.append((mended_t, su, is_soft))

        if not raw_cands:
            continue

        for mended_t, su, is_soft in raw_cands:
            sk = _ara_skeleton(mended_t)
            in_voc = (sk in ara_map) or bool(extra_vocab and sk in extra_vocab)
            has_har = any(unicodedata.category(c).startswith('M') for c in mended_t)
            sc = (
                (130.0 if in_voc else 0.0)
                + 28.0 * skel_votes.get(sk, 0)
                + (10.0 if (has_har and not is_soft) else 0.0)
                - (6.0 if is_soft else 0.0)
                + su
            )
            emit_t = vocalized_by_skel[sk][0] if (is_soft and sk in vocalized_by_skel) else mended_t
            cands.append((sc, emit_t, su, sk))

        cands.sort(key=lambda item: item[0], reverse=True)
        _, win_word, win_su, win_sk = cands[0]
        if not any(unicodedata.category(c).startswith('M') for c in win_word):
            for m_other, _, is_s_o in raw_cands:
                if not is_s_o and any(unicodedata.category(c).startswith('M') for c in m_other):
                    if len(_arabic_graphemes(m_other)) == len(_arabic_graphemes(win_word)):
                        win_word = _transfer_arabic_harakat(m_other, win_word)
                        break

        in_voc_win = (win_sk in ara_map) or bool(extra_vocab and win_sk in extra_vocab)
        eff_su = max(win_su, 62.0) if (in_voc_win and win_su >= 42.0) else win_su

        if len(grp) == 1:
            c0, c1 = clusters[grp[0]]
            # Split two closely-spaced LTR Arabic words bridged by MORPH_CLOSE into one cluster (read RTL as W_right + W_left)
            did_rtl_split = False
            if not in_voc_win and len(win_sk) >= 7 and (c1 - c0) >= 2.6 * h_b:
                comb_ara = dict(ara_map)
                if extra_vocab:
                    comb_ara.update(extra_vocab)
                sub_cols = letter_mask[:, c0:c1].any(axis=0)
                cw_span = c1 - c0
                valleys: list[tuple[int, int]] = []
                in_v, v0 = False, 0
                for vx in range(int(0.20 * cw_span), int(0.80 * cw_span) + 1):
                    if vx < cw_span and not sub_cols[vx] and not in_v:
                        in_v, v0 = True, vx
                    elif (vx >= cw_span or sub_cols[vx]) and in_v:
                        in_v = False
                        if vx - v0 >= 2:
                            valleys.append((c0 + v0, c0 + vx))
                if in_v and int(0.80 * cw_span) - v0 >= 2:
                    valleys.append((c0 + v0, c0 + int(0.80 * cw_span)))
                if valleys:
                    best_ara_sp: tuple[int, str, str] | None = None
                    for cut_s in range(3, len(win_sk) - 2):
                        sk_r = win_sk[:cut_s]   # right word on LTR staff (read 1st in RTL)
                        sk_l = win_sk[cut_s:]   # left word on LTR staff (read 2nd in RTL)
                        if sk_r in comb_ara and sk_l in comb_ara:
                            best_ara_sp = (0, comb_ara[sk_l], comb_ara[sk_r])
                            break
                        if sk_r in comb_ara and len(sk_l) >= 4:
                            lh = [k for k in comb_ara if len(k) >= 3 and abs(len(k) - len(sk_l)) <= 1 and _edit_dist(sk_l, k, 1) == 1]
                            if len(lh) == 1:
                                best_ara_sp = (1, comb_ara[lh[0]], comb_ara[sk_r])
                        elif sk_l in comb_ara and len(sk_r) >= 4:
                            rh = [k for k in comb_ara if len(k) >= 3 and abs(len(k) - len(sk_r)) <= 1 and _edit_dist(sk_r, k, 1) == 1]
                            if len(rh) == 1:
                                best_ara_sp = (1, comb_ara[sk_l], comb_ara[rh[0]])
                    if best_ara_sp is not None:
                        _, w_left, w_right = best_ara_sp
                        target_x = c0 + cw_span * (len(w_left) / max(1, len(w_left) + len(w_right)))
                        gx0, gx1 = min(valleys, key=lambda v: abs(0.5 * (v[0] + v[1]) - target_x))
                        out_tokens.append((w_left, float(first + c0), float(first + gx0), eff_su))
                        out_tokens.append((w_right, float(first + gx1), float(first + c1), eff_su))
                        did_rtl_split = True
            if not did_rtl_split:
                out_tokens.append((win_word, float(first + c0), float(first + c1), eff_su))
        else:
            syls = _partition_arabic_word(win_word, group_core_ws[gi], group_left_tats[gi])
            for pos, (ci, syl_txt) in enumerate(zip(grp, syls)):
                c0, c1 = clusters[ci]
                if syl_txt:
                    out_tokens.append((syl_txt, float(first + c0), float(first + c1), eff_su))
                if pos + 1 < len(grp):
                    nc0, _ = clusters[grp[pos + 1]]
                    hm = 0.5 * (c1 + nc0)
                    out_tokens.append(('-', float(first + hm - 2.0), float(first + hm + 2.0), 92.0))

    if trail_d is not None and out_tokens and out_tokens[-1][0] != '-':
        out_tokens.append(('-', float(first + trail_d[0]), float(first + trail_d[1]), 92.0))
    return _clean_non_eng_words(out_tokens, 'ara')


def _ara_row_quality(row: list[dict]) -> tuple[int, int, int]:
    """Scores an Arabic syllable row by `(liturgical_vocab_letters, word_count, total_arabic_letters)`."""
    if not row:
        return (0, 0, 0)
    ara_map, _ = _liturgical_index('ara')
    voc_lets = 0
    tot_lets = 0
    w_list = _read_words(row)
    for w_parts in w_list:
        sk = _ara_skeleton(''.join(p.get('text', '') for p in w_parts))
        tot_lets += len(sk)
        if sk in ara_map:
            voc_lets += len(sk)
    return (voc_lets, len(row), tot_lets)


def _clean_non_eng_words(
    words: list[tuple[str, float, float, float]],
    band_lang: str,
) -> list[tuple[str, float, float, float]]:
    """Repairs systematic non-English Tesseract token quirks without touching English tokens:
    - Cyrillic/Slavonic (`rus`/`chu`): pre-reform decimal `і` (U+0456) read as `!` inside Cyrillic words
      or immediately preceding a syllable-joining hyphen (`Хр! -` -> `Хрі -`, `т! -` -> `ті -`).
    - Arabic (`ara`): bracket/pipe/tatweel hyphen tokens (`[]`, `[|]`, `[])`, `ـ`) -> `-`, stray `[`/`]`
      clinging to Arabic words stripped, and low-confidence isolated single-digit gap noise dropped.
    """
    if not words or band_lang == 'eng':
        return words
    is_cyr = band_lang in ('rus', 'chu', 'ukr', 'bul', 'srp')
    is_ara = band_lang == 'ara'
    if not (is_cyr or is_ara):
        return words
    out: list[tuple[str, float, float, float]] = []
    n_w = len(words)
    for idx, (tok, left, right, sure) in enumerate(words):
        if is_cyr and any(scripts._is_cyrillic_char(c) for c in tok):
            if len(tok) >= 4 and tok[0].islower() and tok[1].isupper() and tok[0].upper() == tok[1]:
                tok = tok[1:]
            nxt_is_join = (
                idx + 1 < n_w
                and bool(words[idx + 1][0])
                and all(c in JOINS + LINES for c in words[idx + 1][0])
                and any(c in JOINS for c in words[idx + 1][0])
            )
            prv_is_join = (
                idx > 0
                and bool(words[idx - 1][0])
                and all(c in JOINS + LINES for c in words[idx - 1][0])
                and any(c in JOINS for c in words[idx - 1][0])
            )
            cyr_lets = [c for c in tok if scripts._is_cyrillic_char(c)]
            all_up = len(cyr_lets) >= 2 and all(c.isupper() for c in cyr_lets if c.isalpha())
            rep_i = 'І' if all_up else 'і'
            if ('!' in tok or ('1' in tok and (nxt_is_join or prv_is_join or any(c in JOINS for c in tok)))
                    or any(ch in '?$%6' for ch in tok)):
                chars = list(tok)
                for ci, ch in enumerate(chars):
                    if ch in ('?', '$', '%', '6'):
                        prev_cyr = ci > 0 and scripts._is_cyrillic_char(chars[ci - 1])
                        next_cyr = ci + 1 < len(chars) and scripts._is_cyrillic_char(chars[ci + 1])
                        if prev_cyr and next_cyr:
                            chars[ci] = 'Ѣ' if all_up else 'ѣ'
                        continue
                    if ch not in ('!', '1'):
                        continue
                    prev_cyr = ci > 0 and scripts._is_cyrillic_char(chars[ci - 1])
                    next_cyr = ci + 1 < len(chars) and scripts._is_cyrillic_char(chars[ci + 1])
                    next_in_tok_join = ci + 1 < len(chars) and chars[ci + 1] in JOINS
                    at_end_join = (ci == len(chars) - 1) and nxt_is_join
                    if prev_cyr and (next_cyr or next_in_tok_join or at_end_join):
                        chars[ci] = rep_i
                tok = ''.join(chars)
        if not is_ara and '..' in tok and any(scripts.is_lyric_letter(c) for c in tok):
            m_dd = re.match(r'^([^\W\d_]{2,})\.\.([^\W\d_]{2,}[.,;:!?]*)$', tok, flags=re.UNICODE)
            if m_dd and scripts.has_vowel_or_abjad(m_dd.group(1)) and scripts.has_vowel_or_abjad(m_dd.group(2)):
                mid_x = 0.5 * (float(left) + float(right))
                out.append((m_dd.group(1), float(left), mid_x - 1.0, sure))
                out.append(('-', mid_x - 1.0, mid_x + 1.0, max(sure, 70.0)))
                out.append((m_dd.group(2), mid_x + 1.0, float(right), sure))
                continue
        if is_ara:
            if not scripts.has_lyric_letters(tok):
                if set(tok) <= set('[](){}|/\\-–—_\u0640.,<>"\'“”‘’ ') and any(c in '[]-\u0640–—_' for c in tok):
                    out.append(('-', left, right, max(sure, 80.0)))
                    continue
                if (sure < 45.0 and any(c in JOINS + '\u0640' for c in tok)
                        and set(tok) <= set('0123456789[](){}|/\\-–—_\u0640.,<>"\'“”‘’ ')):
                    out.append(('-', left, right, max(sure, 80.0)))
                    continue
                bare_d = tok.strip('.,;:!? "\'“”‘’' + LINES)
                if len(bare_d) == 1 and bare_d.isdigit() and sure < 45.0 and (idx > 0 or n_w > 1):
                    continue
            elif scripts.is_abjad_text(tok):
                tok = tok.strip('[]|"\'“”‘’ ')
                if any(c.isdigit() for c in tok):
                    tok = ''.join(c for c in tok if not c.isdigit())
                if any(c in JOINS for c in tok):
                    segs = [s for s in re.split('([' + re.escape(JOINS) + ']+)', tok) if s]
                    if len(segs) >= 2:
                        ltr_segs = list(reversed(segs))
                        tot_len = max(1, sum(len(s) for s in ltr_segs))
                        span = max(1.0, float(right) - float(left))
                        cur_l = float(left)
                        for seg in ltr_segs:
                            seg_r = cur_l + span * (len(seg) / tot_len)
                            if all(c in JOINS for c in seg):
                                out.append(('-', cur_l, seg_r, max(sure, 80.0)))
                            elif seg:
                                out.append((seg, cur_l, seg_r, sure))
                            cur_l = seg_r
                        continue
        out.append((tok, left, right, sure))
    return out


def read_spaced_strip(
    src: np.ndarray,
    top_in_src: float,
    bot_in_src: float,
    first: float,
    tall: int,
    folder: str,
    name: str,
    files: str | None = None,
    lang: str | None = None,
    extra_vocab: dict[str, str] | None = None,
) -> list[tuple[str, float, float, float]]:
    """Diacritic-preserving horizontal column-cluster stitcher for spaced multilingual lyric strips.

    Preserves full-height upper/lower breathings, accents, Slavonic titlos/superscripts, Cyrillic `Й`/`Ё`,
    and Arabic dots & harakat while collapsing wide musical inter-note gaps so `tesseract --psm 7` never
    drops spaced Arabic/Greek/Cyrillic words, then maps every token back to exact staff `(x0, x1)` px.
    On Arabic (`ara`), virtually rejoins tatweel-split / hyphen-bridged syllable fragments into natural
    RTL cursive words and re-partitions them back across their exact note clusters.
    """
    h_b = max(1.0, float(bot_in_src - top_in_src))
    if src.size == 0:
        return []
    H, W = src.shape[:2]
    if H < 4 or W < 4:
        return []
    use_lang = scripts.LANGUAGE_ALIASES.get((lang or language()).lower(), (lang or language()).lower())
    work_src = src if use_lang == 'ara' else _scrub_melisma_underlines(src, float(top_in_src), float(bot_in_src), is_ara=False)
    thr_otsu, _ = cv2.threshold(work_src, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = int(min(198, max(145, float(thr_otsu) + 10.0)))
    inv = (work_src < thr).astype(np.uint8)
    cnt, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    b0 = max(0.0, float(top_in_src))
    b1 = min(float(H), float(bot_in_src))
    clean_src = work_src.copy()
    keep_ccs: list[tuple[int, int, int, int, int, int]] = []
    for k in range(1, cnt):
        x, y, w, h, area = (int(v) for v in stats[k])
        if area < 2:
            clean_src[lab == k] = 255
            continue
        if h >= max(1.45 * h_b, 0.80 * H) and w <= max(5, int(round(0.22 * h_b))):
            clean_src[lab == k] = 255
            continue
        if (y == 0 and y + h <= b0 + 0.25 * h_b) or (y + h >= H - 1 and y >= b1 - 0.20 * h_b):
            clean_src[lab == k] = 255
            continue
        if w > 5.5 * h_b and w > 5.0 * max(1, h) and h <= max(5, int(round(0.22 * h_b))):
            if y + h <= b0 + 0.15 * h_b or y >= b1 - 0.15 * h_b:
                clean_src[lab == k] = 255
                continue
        if y + h < b0 - 0.65 * h_b or y > b1 + 0.65 * h_b:
            clean_src[lab == k] = 255
            continue
        keep_ccs.append((k, x, y, w, h, area))

    if not keep_ccs:
        return []

    mask = np.zeros_like(inv)
    dash_boxes: list[tuple[int, int]] = []
    for k, x, y, w, h, _ in keep_ccs:
        ym = y + 0.5 * h
        is_dash_cc = (
            max(4, int(round(0.14 * h_b))) <= w <= int(round(0.78 * h_b))
            and h <= max(6, int(round(0.20 * h_b)))
            and w >= 1.9 * max(1, h)
            and b0 + 0.15 * h_b <= ym <= b1 - 0.08 * h_b
        )
        if is_dash_cc:
            has_vert_nb = any(
                ok != k and min(x + w + 2, ox + ow) > max(x - 2, ox)
                for ok, ox, _, ow, _, _ in keep_ccs
            )
            if not has_vert_nb:
                dash_boxes.append((x, x + w))
                clean_src[lab == k] = 255
                continue
        mask[lab == k] = 1

    dash_boxes.sort()
    col_ink = mask.any(axis=0).astype(np.uint8)
    if not col_ink.any():
        return []
    ys_all = np.flatnonzero(mask.any(axis=1))
    eff_hb = max(h_b, min(0.85 * H, float(ys_all[-1] - ys_all[0] + 1))) if (use_lang == 'ara' and ys_all.size) else h_b
    close_w = max(5 if use_lang == 'ara' else 3, int(round((0.24 if use_lang == 'ara' else 0.22) * eff_hb)))
    closed = cv2.morphologyEx(col_ink[None, :], cv2.MORPH_CLOSE, np.ones((1, close_w), np.uint8))[0]
    edges = np.flatnonzero(np.diff(np.concatenate(([0], closed, [0]))))
    clusters: list[tuple[int, int]] = []
    dash_xs: list[tuple[float, float]] = [(float(first + d0), float(first + d1)) for d0, d1 in dash_boxes]
    for x0, x1 in zip(edges[::2], edges[1::2]):
        x0, x1 = int(x0), int(x1)
        sub_m = mask[:, x0:x1]
        ys = np.flatnonzero(sub_m.any(axis=1))
        if ys.size == 0:
            continue
        y0, y1 = int(ys[0]), int(ys[-1]) + 1
        w_c, h_c = x1 - x0, y1 - y0
        if w_c < max(2, int(0.08 * h_b)) and h_c < max(3, int(0.10 * h_b)):
            continue
        clusters.append((x0, x1))
    if not clusters:
        return []

    if use_lang == 'ara':
        # Re-attach any narrow detached RTL initial alif/hamza/waw stroke sitting just to the right of its word body
        if len(clusters) >= 2:
            max_init_w = max(8, int(round(0.30 * h_b)))
            max_init_gap = max(10, int(round(0.36 * h_b)))
            merged_ara_cl: list[tuple[int, int]] = [clusters[0]]
            for cx0, cx1 in clusters[1:]:
                px0, px1 = merged_ara_cl[-1]
                has_mid_dash = any(px1 - 2 <= d0 and d1 <= cx0 + 2 for d0, d1 in dash_boxes)
                if not has_mid_dash and (cx1 - cx0) <= max_init_w and (cx0 - px1) <= max_init_gap:
                    merged_ara_cl[-1] = (px0, cx1)
                else:
                    merged_ara_cl.append((cx0, cx1))
            clusters = merged_ara_cl
        return _read_spaced_strip_arabic(
            clean_src, mask, clusters, dash_boxes, b0, b1,
            first, tall, folder, name, files, extra_vocab=extra_vocab,
        )

    raw_scale = float(tall) / h_b
    scale = raw_scale
    pad_x = max(3, int(round(0.16 * h_b)))

    def _run_non_ara_pass(src_img: np.ndarray, sc_use: float, suf: str) -> list[tuple[str, float, float, float]]:
        e_tall = max(24, int(round(h_b * sc_use)))
        e_pad = max(12, e_tall // 2)
        sp_w = max(22, int(round(0.95 * e_tall)))
        r_subs: list[tuple[int, np.ndarray]] = []
        st_h = 0
        for cx0, cx1 in clusters:
            px0 = max(0, cx0 - pad_x)
            px1 = min(W, cx1 + pad_x)
            sub = src_img[:, px0:px1]
            sc_sub = sub if sc_use == 1.0 else _resize_scaled(sub, sc_use)
            if sc_sub.size == 0:
                continue
            st_h = max(st_h, sc_sub.shape[0])
            r_subs.append((px0, sc_sub))
        if not r_subs or st_h <= 0:
            return []
        sp_arr = np.full((st_h, sp_w), 255, dtype=np.uint8)
        strips_l: list[np.ndarray] = []
        slots_l: list[tuple[int, int, int]] = []
        cx_cur = e_pad
        for idx_s, (px0, sc_sub) in enumerate(r_subs):
            if idx_s > 0:
                strips_l.append(sp_arr)
                cx_cur += sp_w
            if sc_sub.shape[0] < st_h:
                sc_sub = np.vstack([sc_sub, np.full((st_h - sc_sub.shape[0], sc_sub.shape[1]), 255, dtype=np.uint8)])
            sw = sc_sub.shape[1]
            slots_l.append((cx_cur, cx_cur + sw, px0))
            strips_l.append(sc_sub)
            cx_cur += sw
        stitched_l = cv2.copyMakeBorder(np.hstack(strips_l), e_pad, e_pad, e_pad, e_pad, cv2.BORDER_CONSTANT, value=255)
        toks_l: list[tuple[str, float, float, float]] = []
        for text, left, right, sure in (
            _line(stitched_l, folder, f'{name}_{suf}', files)
            if use_lang == language()
            else _line(stitched_l, folder, f'{name}_{suf}', files, lang=use_lang)
        ):
            mid_x = 0.5 * (left + right)
            s_x0, s_x1, px0 = min(
                slots_l,
                key=lambda s: 0.0 if s[0] <= mid_x <= s[1] else min(abs(mid_x - s[0]), abs(mid_x - s[1])),
            )
            cl_l = max(float(s_x0), float(left))
            cl_r = min(float(s_x1), max(cl_l + 1.0, float(right)))
            toks_l.append((text, first + px0 + (cl_l - s_x0) / sc_use, first + px0 + (cl_r - s_x0) / sc_use, sure))
        toks_l.sort(key=lambda item: (item[1], item[2]))
        return toks_l

    out = _run_non_ara_pass(clean_src, scale, 'sp')
    if use_lang in ('grc', 'ell', 'rus', 'chu'):
        mean_su = (sum(it[3] for it in out) / len(out)) if out else 0.0
        if len(out) < 0.85 * len(clusters) or mean_su < 72.0:
            clahe_img = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(clean_src)
            out_enh = _run_non_ara_pass(clahe_img, round(scale * 1.40, 2), 'sp_clahe')
            if _score_lang_probe(out_enh, use_lang) > _score_lang_probe(out, use_lang) * 1.03:
                out = out_enh
        # Rescue individual missed/empty cluster slots (e.g. short 2-letter Greek syllables 'νε' in 'grc')
        if len(out) < len(clusters):
            clahe_src = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(clean_src)
            miss_langs = (use_lang, 'ell') if use_lang == 'grc' else (use_lang,)
            for cx0, cx1 in clusters:
                has_hit = any(
                    max(float(first + cx0 - pad_x), tx0) < min(float(first + cx1 + pad_x), tx1)
                    and scripts.count_lang_script_letters(use_lang, tt)[0] >= 1
                    for tt, tx0, tx1, _ in out
                )
                if has_hit:
                    continue
                px0, px1 = max(0, cx0 - pad_x), min(W, cx1 + pad_x)
                sc_slot = _resize_scaled(clahe_src[:, px0:px1], round(scale * 1.55, 2))
                if sc_slot.size == 0:
                    continue
                s_pad = max(18, int(round(0.6 * sc_slot.shape[0])))
                padded_s = cv2.copyMakeBorder(sc_slot, s_pad, s_pad, s_pad, s_pad, cv2.BORDER_CONSTANT, value=255)
                for m_lg in miss_langs:
                    got = _line(padded_s, folder, f'{name}_slot_{cx0}_{m_lg}', files, lang=m_lg)
                    good_g = [
                        g for g in got
                        if scripts.count_lang_script_letters(use_lang, g[0])[0] >= 1
                        and scripts.count_lang_script_letters(use_lang, g[0])[1] == 0
                    ]
                    if good_g:
                        g_txt = ''.join(g[0] for g in good_g)
                        g_su = sum(g[3] for g in good_g) / len(good_g)
                        out.append((g_txt, float(first + px0), float(first + px1), float(g_su)))
                        break
            out.sort(key=lambda item: (item[1], item[2]))
        out = _split_merged_non_eng_tokens(out, use_lang, extra_vocab=extra_vocab)

    if dash_xs:
        dash_xs.sort()
        lead_d_ne = next(((d0, d1) for d0, d1 in dash_xs if out and d1 <= out[0][1] + 2.0), None)
        trail_d_ne = next(((d0, d1) for d0, d1 in reversed(dash_xs) if out and d0 >= out[-1][2] - 2.0), None)
        out = _dashed(out, dash_xs)
        if lead_d_ne is not None:
            out.insert(0, ('-', lead_d_ne[0], lead_d_ne[1], 90.0))
        if trail_d_ne is not None and out[-1][0] != '-':
            out.append(('-', trail_d_ne[0], trail_d_ne[1], 90.0))
    return _clean_non_eng_words(out, use_lang)


def _no_digits(text: str, first: bool = False) -> str:
    """A word in which Tesseract read a letter as a digit: a 0 that stands alone is the word O, a 1 that stands
    alone is the word I (not at the start of a row or before a full stop: the number of a verse), and among letters
    a 0 is an o and a 1 is an I between capitals and an l between small letters. Other digits stay."""
    # Never substitute Latin O/I/l inside Cyrillic, Church Slavonic, Greek, or Arabic words!
    if not scripts.is_latin_only(text):
        return text
    core = text.strip(STOPS + '\'"‘’“”' + (JOINS + LINES if DIGIT_JOIN else ''))
    if ROUND_SIDE and core.strip(ROUND_SIDE[0]) == '0' and core != '0' and '(0)' not in core:
        return text.replace('0', 'O')
    if core == '0':
        return text.replace('0', 'O')
    if core == '1':
        return text if first or '.' in text else text.replace('1', 'I')
    letters = [sign for sign in text if sign.isalpha()]
    if not letters or not any(sign in '01' for sign in text) or any(sign.isdigit() and sign not in '01' for sign in text):
        return text
    capitals = sum(sign.isupper() for sign in letters) * 2 > len(letters)
    return text.replace('0', 'O' if capitals else 'o').replace('1', 'I' if capitals else 'l')


def _joined(found: list[dict], words: list[tuple[str, float, float, float]], number: int, text: str,
            carried: str = '') -> str:
    """The letters of a piece of a line with the pieces that hyphens join it to: the syllables found so far, and the
    words of the line after the piece. '' where no hyphen joins it to another piece. `carried`: the letters of the
    word that the row before leaves open; they stand before the first word of the line."""
    before, at = '', len(found) - 1
    while at >= 0 and found[at]['join']:
        before, at = found[at]['text'] + before, at - 1
    if at < 0:
        before = carried + before
    after, goes = '', text[-1] in JOINS
    for other, _, _, _ in words[number + 1:]:
        other = other.replace('|', '').strip(LINES)
        if not other:
            continue
        if all(sign in JOINS + LINES + '.,' for sign in other):
            goes = goes or any(sign in JOINS for sign in other)
            continue
        if not goes:
            break
        after, goes = after + other, other[-1] in JOINS
        if not goes:
            break
    return ''.join(sign for sign in (before + text + after).lower() if sign.isalpha()) if before or after else ''


def _pair_spared(found: list[dict], words: list[tuple[str, float, float, float]], number: int, text: str,
                 known: dict[str, int]) -> str | None:
    """The list's word one letter away from a short unsure word that the list does not hold, where that word stands
    between the word before and the word after in the list's text and is the only one (see SURE_PAIR)."""
    pairs = getattr(known, 'pairs', None)
    read = ''.join(sign for sign in text.lower() if sign.isalpha())
    if not pairs or not PAIR or len(read) < 2 or len(read) > PAIR or read in known or not found \
            or any(sign in JOINS for sign in text):
        return None       # a single letter is a stroke, a dot or a letter of the dynamics as often as a word
    at = len(found) - 1
    while at > 0 and found[at - 1]['join']:
        at -= 1
    before = ''.join(sign for part in found[at:] for sign in part['text'].lower() if sign.isalpha())
    after = ''
    for later in range(number + 1, len(words)):
        other = words[later][0].replace('|', '').strip(LINES)
        if other and any(sign.isalpha() for sign in other):
            after = _joined([], words, later, other) or ''.join(sign for sign in other.lower() if sign.isalpha())
            rest = [word[0].replace('|', '').strip(LINES) for word in words[later:]]
            rest = [word for word in rest if word]
            if rest and all(all(sign in JOINS + LINES + '.,' for sign in word) or not any(sign.isalpha() for sign in word)
                            for word in rest[1:]) and (rest[0][-1] in JOINS or any(sign in JOINS for word in rest[1:] for sign in word)):
                return None   # the word after goes on in the next row: its letters here are no word
            break
    if not before or not after or (before, after) in pairs:
        return None
    near = set()
    for place in range(len(read) + 1):
        near.update(read[:place] + sign + read[place:] for sign in ABC)
        if place < len(read):
            near.add(read[:place] + read[place + 1:])
            near.update(read[:place] + sign + read[place + 1:] for sign in ABC)
    meant = [new for new in near if new and new != read and new in known and (before, new) in pairs and (new, after) in pairs]
    if len(meant) != 1:
        return None
    if found[-1]['join']:
        # A hyphen was read between the word before and this piece: the piece is a word of its own only where the word
        # before is a whole word of the list and neither the piece nor the list's word makes a word of the list with it.
        if before not in known or before + read in known or before + meant[0] in known:
            return None
        found[-1]['join'] = False
    return meant[0]


def _in_word(found: list[dict], words: list[tuple[str, float, float, float]], number: int, text: str,
             known: dict[str, int]) -> bool:
    """Whether a piece of a line stands in a word of the list with the pieces that hyphens join it to (see
    SURE_JOIN)."""
    word = _joined(found, words, number, text)
    return bool(word) and word in known


def _at_stops(piece: str) -> list[str]:
    """A piece of a line cut after each stop that stands between two letters (see STOP_INSIDE)."""
    parts, start = [], 0
    for at in range(1, len(piece) - 1):
        if piece[at] in STOPS and piece[at - 1].isalpha() and piece[at + 1].isalpha():
            parts.append(piece[start:at + 1])
            start = at + 1
    return parts + [piece[start:]]


def _syllables(words: list[tuple[str, float, float, float]], known: dict[str, int] | None = None,
               high: float | None = None, carried: str = '', short=None,
               meta: dict | None = None) -> list[dict]:
    """Cuts the words of a line into syllables: {'text', 'x0', 'x1', 'join' (a hyphen follows), 'sure'} each. A hyphen
    stands alone between two syllables, or inside a word that the reader took for one; the line after a held
    syllable is no letter, and a dash after a comma or a full stop is such a line too. `carried`: the letters of the
    word that the row before leaves open (see DIGIT_LIST). `short(text, left, right)`: whether every reading of the
    row holds this short word (see SURE_ALIKE)."""
    found: list[dict] = []
    trailing_junk = False
    pending_lead_join = False
    for number, (text, left, right, sure) in enumerate(words):
        raw_tok = text
        text = text.replace('|', '').strip(LINES)
        if not text:
            continue
        if SECTION and known and '§' in text and len(text.strip(STOPS + JOINS + LINES)) >= 2:
            # A letter that a stroke touches is read as a § (see SECTION): the list of words tells which.
            capital = not any(sign.islower() for sign in text)
            for letter in SECTION:
                tried = text.replace('§', letter.upper() if capital else letter)
                if ''.join(sign for sign in _no_digits(tried).lower() if sign.isalpha()) in known:
                    text = tried
                    break
        if PLUS_T and '+' in text and any(sign.isalpha() for sign in text) and scripts.is_latin_only(text):
            # Handwritten 't' with a wide horizontal crossbar is frequently read as '+' by Tesseract
            # ('+he', '+how', '+es', '+i', '+ion', '+that').
            stripped_t = re.sub(r'\+(?=[tT])|(?<=[tT])\+', '', text)
            a_st = ''.join(sign for sign in stripped_t.lower() if sign.isalpha())
            heads_k = getattr(known, 'heads', None) or {} if known else {}
            if stripped_t != text and a_st and (not known or a_st in known or a_st in heads_k):
                text = stripped_t
            else:
                alpha_chars = [sign for sign in text if sign.isalpha()]
                rep_t = 'T' if (len(alpha_chars) >= 2 and all(sign.isupper() for sign in alpha_chars)) else 't'
                text = text.replace('+', rep_t)
        if DIGITS:
            digit, text = text, _no_digits(text, first=number == 0)
            # Pure-digit '10' -> 'to' and single-digit '3'/'5'/'8' (or 'a3') -> 'a' strictly between bigram-backed English words.
            bare_d = text.strip(STOPS + '\'"‘’“”')
            if known and number > 0 and bare_d in ('10', '3', '5', '8', 'a3') and not text.rstrip().endswith(':'):
                pairs = getattr(known, 'pairs', None) or frozenset()
                prev_a = ''
                if found:
                    k_p = len(found) - 1
                    while k_p > 0 and found[k_p - 1].get('join'):
                        k_p -= 1
                    prev_a = ''.join(c for p in found[k_p:] for c in p['text'].lower() if c.isalpha())
                next_a = ''
                for nxt_t, _, _, _ in words[number + 1:]:
                    nxt_c = ''.join(c for c in nxt_t.lower() if c.isalpha())
                    if nxt_c:
                        next_a = nxt_c
                        break
                if bare_d == '10':
                    if ((prev_a and (prev_a, 'to') in pairs) or (next_a and ('to', next_a) in pairs)) \
                            and (prev_a in known or next_a in known):
                        text = text.replace('10', 'to')
                elif prev_a and next_a and (prev_a, next_a) not in pairs \
                        and (prev_a, 'a') in pairs and ('a', next_a) in pairs:
                    text = text.replace(bare_d, 'a')
            # Mixed digit '9' beside letters/0/1 (e.g. '9l0', '9lo', '910' -> 'glo' before '-ry') when it makes a
            # known word or a known hyphenated word head.
            if known and '9' in text and any(c.isalpha() or c in '01' for c in text.replace('9', '')):
                cand9 = text.replace('9', 'g').replace('0', 'o').replace('1', 'l')
                a9 = ''.join(c for c in cand9.lower() if c.isalpha())
                j9 = _joined(found, words, number, cand9, carried)
                heads = getattr(known, 'heads', None) or {}
                if len(a9) >= 3 and ((j9 and j9 in known) or (a9 in known) or (a9 in heads)):
                    text = cand9
            other = ''.join('i' if was == '1' and now == 'l' else now for was, now in zip(digit, text)) \
                if len(digit) == len(text) else text
            if DIGIT_LIST and known and other != text:
                # A 1 that was read as an l can be an i: the list of words tells.
                alone = tuple(''.join(sign for sign in word.lower() if sign.isalpha()) for word in (text, other))
                ways = [tuple(_joined(found, words, number, word, lead) for word in (text, other)) for lead in (carried, '')]
                for with_l, with_i in [way for way in ways if way[0]] + [alone]:
                    if with_l in known or with_i in known:
                        text = text if with_l in known else other
                        break
        if ROUND and known and known.get('o', 0) >= 2:
            core = text.strip(STOPS + '\'"‘’“”')
            if core in ROUND[0] or (core == ROUND[1] and high and right - left >= ROUND[2] * high and not (
                    number + 1 < len(words) and words[number + 1][0][:1].isdigit())):
                text = text.replace(core, 'O')
            elif ROUND_SIDE and core != core.strip(ROUND_SIDE[0]) and '(' + core.strip(ROUND_SIDE[0]) + ')' not in core \
                    and core.strip(ROUND_SIDE[0]) in ROUND[0] + tuple(ROUND_SIDE[1]):
                text = text.replace(core.strip(ROUND_SIDE[0]), 'O')
        if DIGIT_END and known:
            marks = STOPS + JOINS + LINES + '\'"‘’“”'
            core = text.rstrip(marks)
            stray, hand = DIGIT_END
            bare = core.rstrip(stray).rstrip('\'"‘’“”') if stray else core
            if bare != core and bare and not any(sign.isdigit() for sign in bare) \
                    and ''.join(sign for sign in bare.lower() if sign.isalpha()) in known:
                text = bare + text[len(core):]
            elif hand and core[-1:] and core[-1] in hand and not any(sign.isdigit() for sign in core[:-1]) \
                    and core[:-1].isalpha() and core[:-1].lower() + 's' in known:
                text = core[:-1] + 's' + text[len(core):]
        if all(sign in JOINS + LINES + '.,\u0640' for sign in text):
            if found and any(sign in JOINS + '\u0640' for sign in text) and found[-1]['text'][-1] not in STOPS:
                found[-1]['join'] = True
            elif not found and not known and any(sign in JOINS + '\u0640' for sign in text):
                pending_lead_join = True
            continue
        # Strip Unicode symbol artifacts that Tesseract occasionally hallucinates on slurs/ties/hyphens
        # (e.g. '™' which NFKD-normalizes to 'tm', corrupting 'ES™-' -> 'estm' or 'A™-' -> 'atm'),
        # and backslash-attached stroke dust (e.g. "glo\'f" -> "glo", "[\KING" -> "KING").
        pre_sym = text
        text = re.sub(r'[™®©°¬§£¥¢•«»]', '', text)
        if '\\' in text:
            text = re.sub(r"\\['’`]?[A-Za-z]$", '', text)
            text = re.sub(r'^[\[\]\\]+', '', text)
        letters = sum(scripts.is_lyric_letter(sign) for sign in text)
        # Drop impossibly narrow 1-2 letter non-i/l specks (e.g. a 4-5 px punctuation dot misread as 'A,' or 'Ao,').
        if high and 1 <= letters <= 2 and (right - left) < 0.22 * high:
            a1_n = ''.join(c.lower() for c in text if scripts.is_lyric_letter(c))
            if a1_n and not all(c in ('i', 'l') for c in a1_n):
                continue
        if letters == 0:
            if meta is not None and found:
                bare_raw = raw_tok.strip('|[]{}()')
                # Interior pure digit (e.g. '3' for degraded 'a' in 'by 3 star') or trailing non-barline junk.
                if bare_raw.isdigit() and number + 1 < len(words):
                    meta['dropped'] = True
                elif bare_raw and bare_raw not in ('.', ',', ';', ':', '!', '?') \
                        and (found[-1].get('join') or any(c in '™®©><"\'' for c in pre_sym)):
                    trailing_junk = True
            continue
        trailing_junk = False
        spared = False
        is_abjad_short = (not known) and scripts.is_abjad_text(text) and (not high or (right - left) >= 0.22 * high)
        if not is_abjad_short and sure < SURE[0] and letters < 3 and not (
                SURE[1] and known and ''.join(sign for sign in text.lower() if sign.isalpha()) in known) \
                and not (SURE_JOIN and known and _in_word(found, words, number, text, known)):
            # Keep a single-letter consonant between an open hyphen and an OOV next syllable (e.g. 'glo- R(8) fy' -> 'glo-ri-fy').
            mid_keep = False
            if known and letters == 1 and found and found[-1].get('join') and number + 1 < len(words):
                nxt_t = next((w[0] for w in words[number + 1:] if any(c.isalpha() for c in w[0])), '')
                nxt_a = ''.join(c for c in nxt_t.lower() if c.isalpha())
                if nxt_a and nxt_a not in known:
                    mid_keep = True
            if not mid_keep:
                spared = short is not None and short(text, left, right)
                if not spared and short is not None and SURE_PAIR and known:
                    meant = _pair_spared(found, words, number, text, known)
                    if meant:
                        # It stays as the list's word: a step after the choice of the reading would take another reading's
                        # word at its place, where the list lacks the word as it was read (OTHER_SIZE took 'lo!').
                        places = [at for at, sign in enumerate(text) if sign.isalpha()]
                        new = meant.upper() if len(places) > 1 and all(text[at].isupper() for at in places) \
                            else meant.capitalize() if text[places[0]].isupper() else meant
                        text, spared = text[:places[0]] + new + text[places[-1] + 1:], True
                if not spared:
                    if meta is not None:
                        meta['dropped'] = True
                    continue
        # The pieces between hyphens, each with its share of the word's width.
        wide = (right - left) / max(1, len(text))
        at = 0
        for piece in re.split('([' + re.escape(JOINS) + ']+|[' + re.escape(LINES) + ']+)', text):
            if piece and piece[0] in JOINS:
                if found and found[-1]['text'][-1] not in STOPS:
                    found[-1]['join'] = True
            elif piece and piece[0] not in LINES and any(scripts.is_lyric_letter(sign) for sign in piece):
                start = at
                for part in _at_stops(piece) if STOP_INSIDE else [piece]:
                    # Strip stray dust-speck interior apostrophes in non-contraction tokens (e.g. "t'o" -> "to",
                    # "m'ight" -> "might", "k'ind" -> "kind", "ve'rse" -> "verse", "la-d'y" -> "la-dy", "dwel-lin'g").
                    if "'" in part or '’' in part or '‘' in part:
                        norm_p = part.replace('’', "'").replace('‘', "'")
                        alpha_p = ''.join(ch for ch in norm_p.lower() if ch.isalpha())
                        prev_joined = bool(found and found[-1].get('join'))
                        if len(alpha_p) == 2 and norm_p.lower().strip(STOPS) not in {"i'm", "i'd"} \
                                and (prev_joined or not known or alpha_p in known):
                            if re.match(r"^[A-Za-z]['][A-Za-z][.,;:!?]*$", norm_p):
                                part = norm_p.replace("'", '')
                        elif len(alpha_p) >= 3 and re.match(r"^[A-Za-z]+['][A-Za-z]+[.,;:!?]*$", norm_p):
                            bare_ap = norm_p.lower().strip(STOPS)
                            pre_ap, suf_ap = bare_ap.split("'", 1)
                            _CONTR_SUF = {'s', 'd', 't', 'm', 'll', 've', 're', 'st', 'th', 'n', 'r', 'rs', 'ry', 'er', 'reign', 'est', 'eth'}
                            _CONTR_PRE = {'o', 'e', 'ne', 'ev', 'th', 'l', 'd'}
                            if suf_ap not in _CONTR_SUF and pre_ap not in _CONTR_PRE and known:
                                prev_a = ''.join(ch for ch in found[-1]['text'].lower() if ch.isalpha()) if prev_joined else ''
                                if known.get(alpha_p, 0) >= 2 or (prev_joined and prev_a and known.get(prev_a + alpha_p, 0) >= 1):
                                    part = norm_p.replace("'", '')
                    if part.startswith('\u0640') and found and found[-1]['text'][-1] not in STOPS:
                        found[-1]['join'] = True
                    found.append({'text': part, 'x0': left + wide * start, 'x1': left + wide * (start + len(part)),
                                  'join': bool(part.endswith('\u0640') and scripts.is_abjad_text(part)), 'sure': sure})
                    if pending_lead_join and len(found) == 1:
                        found[0]['lead_join'] = True
                        pending_lead_join = False
                    if spared:
                        found[-1]['spared'] = True
                    start += len(part)
            at += len(piece)
    if meta is not None and trailing_junk:
        meta['dropped'] = True
    return found


def _pieces(text: str, columns: np.ndarray) -> list[tuple[int, int]]:
    """The pieces of ink of a word, column by column: (first column, last column) each. Pieces a px apart are one
    sign, and where one sign is missing, a piece much wider than the others is two signs that touch."""
    runs, start = [], None
    for column, inked in enumerate(list(columns) + [False]):
        if inked and start is None:
            start = column
        elif not inked and start is not None:
            runs.append((start, column - 1))
            start = None
    if not text:
        return runs
    while len(runs) > len(text) and len(runs) >= 2:
        gaps = [runs[number + 1][0] - runs[number][1] - 1 for number in range(len(runs) - 1)]
        least = min(range(len(gaps)), key=lambda number: gaps[number])
        if gaps[least] > CUT[3]:
            break
        runs[least:least + 2] = [(runs[least][0], runs[least + 1][1])]
    if len(runs) == len(text) - 1 and len(runs) >= 3:
        wide = [piece[1] - piece[0] + 1 for piece in runs]
        most = max(range(len(wide)), key=lambda number: wide[number])
        if wide[most] >= CUT[4] * float(np.median(wide)):
            begin, end = runs[most]
            runs[most:most + 1] = [(begin, (begin + end) // 2), ((begin + end) // 2 + 1, end)]
    return runs


def _pitch(texts: list[str], pieces: list[list[tuple[int, int]]]) -> tuple[float, float] | None:
    """How far apart the letters of a row stand, centre to centre: (the usual distance, how much the distances
    differ: the middle four fifths of them, as a share of the usual one). None with under eight distances. A
    typewriter sets each letter in a box of one width: its distances differ little."""
    apart = []
    for text, runs in zip(texts, pieces):
        if len(runs) != len(text):
            continue
        middle = [(first + last) / 2 for first, last in runs]
        apart += [middle[number + 1] - middle[number] for number in range(len(runs) - 1)
                  if text[number].isalpha() and text[number + 1].isalpha()]
    if len(apart) < 8:
        return None
    usual = float(np.median(apart))
    return usual, float(np.percentile(apart, 90) - np.percentile(apart, 10)) / max(1.0, usual)


def _mute(piece: str) -> bool:
    """Whether a piece of a word holds letters and no vowel."""
    letters = [sign for sign in piece.lower() if sign.isalpha()]
    return bool(letters) and all(sign in ABC and sign not in VOWELS for sign in letters)


def _mute_cut(text: str, cut: int, voiced: bool = True) -> bool:
    """Whether a cut before sign `cut` leaves a vowelless piece on either side of a hyphenated word,
    or leaves a vowelless Cyrillic/Greek fragment (e.g. 'Свя-' -> 'Св'+'я', 'мерт-' -> 'мер'+'т')."""
    marks = JOINS + LINES
    before, after = text[:cut], text[cut:]
    if not voiced:
        if any(scripts._is_cyrillic_char(c) or scripts._is_greek_char(c) for c in text):
            b_piece = re.split('[' + re.escape(marks) + ']', before)[-1]
            a_piece = re.split('[' + re.escape(marks) + ']', after)[0]
            return any(
                any(scripts._is_cyrillic_char(c) or scripts._is_greek_char(c) for c in p)
                and not any(scripts.is_vowel(c) for c in p)
                for p in (b_piece, a_piece)
            )
        return False
    pieces = []
    if any(sign in marks for sign in before):
        pieces.append(re.split('[' + re.escape(marks) + ']', before)[-1])
    if any(sign in marks for sign in after):
        pieces.append(re.split('[' + re.escape(marks) + ']', after)[0])
    return any(_mute(piece) for piece in pieces)


def _cut_wide(words: list[tuple[str, float, float, float]], grey: np.ndarray, band: dict,
              voiced: bool = False) -> list[tuple[str, float, float, float]]:
    """Cuts a word at its wide gaps. Where the words of a row stand close under quick notes, Tesseract reads two or
    three of them as one word. The pieces of ink in the word's box are counted, column by column: when each sign of
    the word is one piece, the gaps between the pieces are the gaps between its signs. A gap beside a hyphen is wide
    in any word and does not count. In a row from a typewriter the gap beside a thin letter (i, l) is wide in any
    word: there two words are parted only where their letters stand further apart than a letter's box. `voiced`: the
    words of the page fit the list of words, and each piece at a cut holds a vowel (see CUT_VOWEL)."""
    found = []
    high = band['bottom'] - band['top']
    boxes = [(max(0, int(round(left))), min(grey.shape[1], int(round(right)) + 1)) for _, left, right, _ in words]
    pieces = [_pieces(text, (grey[int(band['top']):int(band['bottom']) + 1, first:last] < 128).any(axis=0))
              for (text, _, _, _), (first, last) in zip(words, boxes)]
    pitch = _pitch([text for text, _, _, _ in words], pieces)
    typed = pitch is not None and pitch[1] <= CUT[5]
    for (text, left, right, sure), (first, _), runs in zip(words, boxes, pieces):
        cuts = []
        if len(runs) == len(text) and len(text) >= 2 * CUT[2]:
            gaps = [runs[number + 1][0] - runs[number][1] - 1 for number in range(len(runs) - 1)]
            free = [number for number in range(len(gaps)) if text[number] not in JOINS + LINES and text[number + 1] not in JOINS + LINES]
            if len(free) >= 2:
                usual = float(np.median([gaps[number] for number in free]))
                cuts = [number + 1 for number in free if gaps[number] >= CUT[0] * high and gaps[number] >= CUT[1] * max(1.0, usual)]
                if typed:
                    cuts = [number for number in cuts
                            if (runs[number][0] + runs[number][1]) / 2 - (runs[number - 1][0] + runs[number - 1][1]) / 2 >= CUT[6] * pitch[0]]
                if CUT_VOWEL:
                    cuts = [number for number in cuts if not _mute_cut(text, number, voiced)]
                # Never cut immediately after a single letter following a hyphen (e.g. '-lu-ija,' -> '-lu-i' + 'ja,').
                cuts = [number for number in cuts if not (number >= 2 and text[number - 2] in JOINS)]
                edges = [0] + cuts + [len(text)]
                if any(sum(sign.isalpha() for sign in text[begin:end]) < CUT[2] for begin, end in zip(edges, edges[1:])):
                    cuts = []
        if not cuts:
            found.append((text, left, right, sure))
            continue
        edges = [0] + cuts + [len(text)]
        for begin, end in zip(edges, edges[1:]):
            found.append((text[begin:end], float(first + runs[begin][0]), float(first + runs[end - 1][1]), sure))
    return found


class _Known(dict):
    """The list of words by letters alone (see _known), with `pairs`: the words that follow each other in the
    list's text (see PAIR), and `heads`: the beginnings of the words that the list parts, each with how often the
    list parts a word there (see MEND_HEAD)."""
    pairs: frozenset = frozenset()
    heads: dict | None = None


_KNOWN_CACHE: list = [None, None, None]
_WAYS_CACHE: list = [None, None, None, None]


def _lex_sig(lex) -> tuple:
    return (
        id(lex),
        len(lex) if lex else 0,
        len(getattr(lex, 'parts', None) or ()),
        len(getattr(lex, 'pairs', None) or ()),
        bool(MEND_HEAD),
    )


def _known(lex) -> dict[str, int]:
    """The list of words by letters alone: {the letters of a word: how often}, and the pairs of words that follow
    each other in the list's text (`lex.pairs`) as `pairs`."""
    if lex is not None:
        sig = _lex_sig(lex)
        with _OCR_CACHE_LOCK:
            if _KNOWN_CACHE[0] is lex and _KNOWN_CACHE[1] == sig:
                return _KNOWN_CACHE[2]

    def plain(word: str) -> str:
        return ''.join(sign for sign in word.lower() if sign.isalpha())

    known = _Known()
    for word, count in (lex or {}).items():
        letters = plain(word)
        known[letters] = known.get(letters, 0) + count
    known.pairs = frozenset((plain(first), plain(second)) for first, second in (getattr(lex, 'pairs', None) or ()))
    if MEND_HEAD:
        # The beginnings of the words that the list parts ('shep' of 'shep-herds', 'al' and 'alle' of 'al-le-lu-ia'),
        # each with how often the list parts a word there.
        known.heads = {}
        for parts, count in (getattr(lex, 'parts', None) or {}).items():
            way = [plain(part) for part in parts]
            for cut in range(1, len(way) if all(way) else 0):
                head = ''.join(way[:cut])
                known.heads[head] = known.heads.get(head, 0) + count
    if lex is not None:
        with _OCR_CACHE_LOCK:
            _KNOWN_CACHE[:] = [lex, _lex_sig(lex), known]
    return known


def _ways(lex, known: dict[str, int]) -> dict[str, tuple[str, ...]]:
    """How the list of words parts its words into syllables: {the letters of a word: its syllables}, for the words
    that the list parts in one way most of the times (`lex.parts`: {the syllables of a word: how often}; a list
    with no parted words gives none)."""
    if not PARTS:
        return _Ways()
    if lex is not None:
        sig = (*_lex_sig(lex), PARTS)
        with _OCR_CACHE_LOCK:
            if _WAYS_CACHE[0] is lex and _WAYS_CACHE[1] is known and _WAYS_CACHE[2] == sig:
                return _WAYS_CACHE[3]
    ways: dict[str, tuple[tuple[str, ...], int]] = {}
    for parts, count in (getattr(lex, 'parts', None) or {}).items():
        way = tuple(''.join(sign for sign in part.lower() if sign.isalpha()) for part in parts)
        word = ''.join(way)
        if len(way) > 1 and all(way) and count >= PARTS[0] and count >= PARTS[1] * known.get(word, 0) \
                and count > ways.get(word, (None, 0))[1]:
            ways[word] = (way, count)
    found = _Ways({word: way for word, (way, _) in ways.items()})
    found.parted = {''.join(sign for part in parts for sign in part.lower() if sign.isalpha())
                    for parts in (getattr(lex, 'parts', None) or {}) if len(parts) > 1}
    if lex is not None:
        with _OCR_CACHE_LOCK:
            _WAYS_CACHE[:] = [lex, known, (*_lex_sig(lex), PARTS), found]
    return found


class _Ways(dict):
    """How the list parts its words (see _ways), with `parted`: every word that the list parts in any way."""
    parted: set = set()


def _apart(one: str, two: str) -> int:
    """How many letters two words are apart: letters added, taken away or read otherwise."""
    last = list(range(len(two) + 1))
    for row, sign in enumerate(one, 1):
        now = [row]
        for column, other in enumerate(two, 1):
            now.append(min(last[column] + 1, now[-1] + 1, last[column - 1] + (sign != other)))
        last = now
    return last[-1]


def _by_way(syllables: list[dict], known: dict[str, int], ways: dict[str, tuple[str, ...]]) -> list[dict]:
    """A word of several syllables that the list does not hold becomes the list's word that its neighbours and its
    syllables name (MEND_WAY); a word whose first hyphen was not read is the word before it with it. A capital stays
    where it was read at the start of the word, and a word that was read in capitals stays in capitals."""
    pairs = getattr(known, 'pairs', None) or frozenset()

    def letters(word: list[dict]) -> str:
        return ''.join(sign for part in word for sign in part['text'].lower() if sign.isalpha())

    words = _read_words(syllables)
    texts = [letters(word) for word in words]
    done: set[int] = set()
    for number, word in enumerate(words):
        if number in done or not texts[number] or min(part.get('sure', 0.0) for part in word) >= MEND[2]:
            continue
        has_stub_cur = len(word) >= 2 and any(
            not letters([p]) or (len(letters([p])) == 1 and letters([p]) not in VOWELS) for p in word
        )
        has_stub_prev = number > 0 and len(words[number - 1]) >= 2 and any(
            not letters([p]) or (len(letters([p])) == 1 and letters([p]) not in VOWELS) for p in words[number - 1]
        )
        if texts[number] in known and not has_stub_cur and not has_stub_prev:
            continue
        for span in range(1, MEND_WAY[3] + 1):
            first = number - span + 1
            if first < 1 or number + 1 >= len(words) or any(at in done for at in range(first, number)):
                continue
            parts = [part for at in range(first, number + 1) for part in words[at]]
            if len(parts) < MEND_WAY[0] or any(
                len(words[at]) > 2 or (len(words[at]) == 2 and texts[at] in known and all(
                    any(ch in VOWELS for ch in letters([p])) for p in words[at]
                ))
                for at in range(first, number)
            ):
                continue        # words before it in the span are single pieces or broken OOV/vowelless stubs whose hyphen was lost
            pieces = [letters([part]) for part in parts]
            read, before, after = ''.join(pieces), texts[first - 1], texts[number + 1]
            if not all(pieces) or not before or not after:
                continue
            meant = [new for new, way in ways.items() if len(way) == len(parts)
                     and (new[0] == read[0] or (len(parts) >= 4 and (has_stub_cur or has_stub_prev)))
                     and known.get(new, 0) >= MEND_WAY[2] and (before, new) in pairs and (new, after) in pairs
                     and all(_apart(piece, syllable) <= MEND_WAY[1] for piece, syllable in zip(pieces, way))]
            if len(meant) != 1:
                continue
            # The page's own hyphens say where the syllables end: the list's word is cut where it is nearest to the
            # pieces that were read, and the list's way wins a tie.
            # Each syllable holds a vowel, and of cuts as near, the one whose syllables begin with a consonant before a
            # vowel ('na-ti-vi-ty', not 'nat-i-vi-ty').
            whole, cut = meant[0], ways[meant[0]]

            def cost(way: tuple[str, ...]) -> tuple[int, int]:
                return (sum(_apart(piece, syllable) for piece, syllable in zip(pieces, way)),
                        -sum(len(syllable) > 1 and syllable[0] not in VOWELS and syllable[1] in VOWELS for syllable in way[1:]))

            best = cost(cut)
            for ends in itertools.combinations(range(1, len(whole)), len(parts) - 1):
                bounds = (0,) + ends + (len(whole),)
                way = tuple(whole[bounds[at]:bounds[at + 1]] for at in range(len(parts)))
                if all(any(sign in VOWELS for sign in syllable) for syllable in way) and cost(way) < best:
                    best, cut = cost(way), way
            capitals = False
            for at, (part, syllable) in enumerate(zip(parts, cut)):
                text = part['text']
                spots = [place for place, sign in enumerate(text) if sign.isalpha()]
                start, end = spots[0], spots[-1]
                capitals = capitals or sum(sign.isupper() for sign in text) > max(1, sum(sign.islower() for sign in text))
                # A capital inside a word is a misread small letter ('Na- I- vi- ty'), unless the word is read in capitals.
                new = syllable.upper() if capitals else syllable.capitalize() if at == 0 and text[start].isupper() else syllable
                part['text'] = text[:start] + new + text[end + 1:]
            for part in parts[:-1]:
                part['join'] = True
            done.update(range(first, number + 1))
            break
    return syllables


def _between(syllables: list[dict], known: dict[str, int], others: list[list[dict]] = ()) -> list[dict]:
    """A short word that the list of words does not hold becomes the list's word one letter away that stands
    between its two neighbours in the list's text (see PAIR), or one letter away from the short word that another
    reading of the row holds at its place (`others`, see PAIR_SEEN). Capitals and signs stay as they were read."""
    pairs = getattr(known, 'pairs', None) or frozenset()

    def letters(word: list[dict]) -> str:
        return ''.join(sign for part in word for sign in part['text'].lower() if sign.isalpha())

    words = _read_words(syllables)
    texts = [letters(word) for word in words]
    for number in range(1, len(words) - 1):
        read = texts[number]
        if len(words[number]) != 1 or not read or len(read) > PAIR or read in known:
            continue
        before, after = texts[number - 1], texts[number + 1]

        def meant_by(seen: set[str]) -> list[str]:
            near = set()
            for word in seen:
                for at in range(len(word) + 1):
                    near.update(word[:at] + sign + word[at:] for sign in ABC)
                    if at < len(word):
                        near.add(word[:at] + word[at + 1:])
                        near.update(word[:at] + sign + word[at + 1:] for sign in ABC)
            return [new for new in near if new and new != read and new in known
                    and (before, new) in pairs and (new, after) in pairs]

        meant = meant_by({read})
        if not meant and PAIR_SEEN and others:
            # Only where the word itself is one letter from no such word: the others' words are asked after it.
            left, right, seen = words[number][0]['x0'], words[number][-1]['x1'], set()
            for other in others:
                for there in _read_words(other):
                    text, first, last = letters(there), there[0]['x0'], there[-1]['x1']
                    if len(there) == 1 and text and len(text) <= PAIR and text not in known \
                            and min(right, last) - max(left, first) >= PAIR_SEEN * max(right - left, last - first, 1e-6):
                        seen.add(text)
            meant = meant_by(seen) if seen else []
        if len(meant) != 1:
            continue
        part = dict(words[number][0])
        text = part['text']
        places = [at for at, sign in enumerate(text) if sign.isalpha()]
        new = meant[0].upper() if text[places[0]].isupper() and all(text[at].isupper() for at in places) and len(places) > 1 \
            else meant[0].capitalize() if text[places[0]].isupper() else meant[0]
        part['text'] = text[:places[0]] + new + text[places[-1] + 1:]
        words[number][0] = part
        texts[number] = meant[0]
    return [part for word in words for part in word]


def _whole(syllables: list[dict], known: dict[str, int], ways: dict[str, tuple[str, ...]],
           bar_xs: list[float] | None = None) -> list[dict]:
    """Pieces side by side that are one word of the list become that word again (see ONE). _parted() parts it as
    the list does afterwards."""
    parted = getattr(ways, 'parted', set())

    def letters(part: dict) -> str:
        return ''.join(sign for sign in part['text'].lower() if sign.isalpha())

    def word(text: str) -> bool:
        return known.get(text, 0) >= 1 and (len(text) > 1 or text in 'aio')

    def lone(text: str) -> bool:
        return len(text) == 1 and text not in VOWELS          # one letter that is no syllable: what a misread leaves

    def one(run: list[dict]) -> dict:
        return dict(run[0], text=''.join(part['text'] for part in run), x1=run[-1]['x1'], join=run[-1]['join'])

    # The words as they were read: syllables with a hyphen between them are one word.
    words: list[list[dict]] = [[]]
    for number, part in enumerate(syllables):
        words[-1].append(part)
        if not part['join'] and number + 1 < len(syllables):
            words.append([])
    for number, run in enumerate(words):
        # A word that was read with a hyphen and that the list never parts, where a piece is no syllable (it holds
        # no vowel) or a 1-syllable word was split across a diphthong/silent-e tail: collapse back to one syllable.
        whole = ''.join(letters(part) for part in run)
        beside = [''.join(letters(part) for part in other) for other in words[max(0, number - 1):number] + words[number + 1:number + 2]]
        pieces = [letters(part) for part in run]
        has_vowelless = any(not any(sign in VOWELS for sign in text) for text in pieces)
        is_1syl_tail = (
            len(run) == 2 and len(whole) <= 6 and known.get(whole, 0) >= 1
            and len(pieces[0]) >= 2 and any(c in VOWELS for c in pieces[0])
            and (has_vowelless or (
                sum(c in VOWELS for c in pieces[0]) == 1
                and pieces[1] in ('u', 're', 'dge', 'se', 'ce', 'te', 've', 'ne', 'me', 'ze')
            ) or (pieces[0].endswith('i') and pieces[1] == 'ed'))
        )
        if len(run) > 1 and all(pieces) and known.get(whole, 0) >= 1 and whole not in parted and whole not in ways \
                and not run[-1]['join'] and all(any(sign in VOWELS for sign in text) for text in beside + pieces[:1]) \
                and (is_1syl_tail or (known.get(whole, 0) >= ONE[0] and not any(lone(text) for text in pieces) and has_vowelless)):
            # (A piece beside it that has no vowel is no syllable: it belongs to this word, a longer one. And a first
            # piece with no vowel is the end of the word before: 'as k-ing'.)
            words[number] = [one(run)]
    found: list[dict] = []
    at = 0
    while at < len(words):
        done = False
        for count in range(ONE[1], 1, -1):
            runs = words[at:at + count]
            parts = [part for run in runs for part in run]
            if len(runs) < count or len(parts) > ONE[1]:
                continue
            texts = [''.join(letters(part) for part in run) for run in runs]
            whole = ''.join(texts)
            if not all(texts) or known.get(whole, 0) < ONE[0] or all(word(text) for text in texts):
                continue
            if any(lone(letters(part)) for part in parts) or parts[-1]['join']:
                continue          # (a hyphen after the last piece, at the end of the row: the word goes on)
            if whole not in ways and whole in parted:
                continue          # the list parts the word in more than one way
            if len(ways.get(whole, ())) > len(parts):
                continue          # fewer syllables than the list has (see PARTS)
            beside = [''.join(letters(part) for part in run) for run in words[max(0, at - 1):at] + words[at + count:at + count + 1]]
            if not all(word(text) for text in beside):
                continue          # a piece is left over beside it: the word may be a longer one that the list lacks
            if any(known.get(text + whole, 0) or known.get(whole + text, 0) for text in beside):
                continue          # with the word beside it, it is a longer word that the list holds seldom
            before, after = ''.join(letters(part) for part in words[at - 1]) if at else '', beside[-1] if at + count < len(words) else ''
            if (after and not word(texts[-1]) and word(texts[-1] + after)) or (before and not word(texts[0]) and word(before + texts[0])):
                continue          # the piece that is no word is one with the word at its other side ('the se raphim')
            spans_bar = bool(bar_xs) and any(
                parts[idx_p]['x1'] <= bx <= parts[idx_p + 1]['x0']
                for idx_p in range(len(parts) - 1) for bx in (bar_xs or ())
            )
            if len(ways.get(whole, ())) == len(parts):
                # As many syllables as the list has: keep each syllable separate and hyphen-joined as one word.
                found.extend(dict(part, join=True) for part in parts[:-1])
                found.append(parts[-1])
            elif spans_bar:
                # Explicitly separated across a system barline: preserve barline/printed breaks while
                # re-merging adjacent pieces that _cuts() artificially split inside a single printed syllable.
                groups: list[list[dict]] = [[parts[0]]]
                for part in parts[1:]:
                    prev_p = groups[-1][-1]
                    crosses_bar = any(prev_p['x1'] <= bx <= part['x0'] for bx in (bar_xs or ()))
                    if not crosses_bar and not prev_p['join'] and (part['x0'] - prev_p['x1']) <= 2.0:
                        groups[-1].append(part)
                    else:
                        groups.append([part])
                merged_parts = [one(g) if len(g) > 1 else g[0] for g in groups]
                found.extend(dict(part, join=True) for part in merged_parts[:-1])
                found.append(merged_parts[-1])
            else:
                found.append(one(parts))
            at += count
            done = True
            break
        if not done:
            found.extend(words[at])
            at += 1
    return found


def _parted(syllables: list[dict], ways: dict[str, tuple[str, ...]]) -> list[dict]:
    """Parts the words into syllables as the list of words does, where a word was read in fewer syllables than the
    list parts it into ('mercy' under two notes, or 'mer cy' whose hyphen the scan lost). Each letter keeps its
    place in the row: the letters of a syllable that was read stand evenly in its width."""
    found: list[dict] = []
    word: list[dict] = []
    for number, syllable in enumerate(syllables):
        word.append(syllable)
        if syllable['join'] and number + 1 < len(syllables):
            continue
        signs = [(part, at) for part in word for at in range(len(part['text']))]
        p_alphas = [''.join(c for c in p['text'].lower() if c.isalpha()) for p in word]
        way = ways.get(''.join(p_alphas))
        if way and len(way) > len(word):
            ends, letters = [], 0          # the number of the last sign of each syllable
            for piece in way:
                letters += len(piece)
                ends.append(letters)
            if len(word) >= 2:
                # Preserve explicit printed hyphen boundaries (e.g. PERSECUT-ED -> PER-SE-CUT-ED rather than PER-SE-CU-TED)
                # by snapping the closest lexicon boundary within <=2 letters when all resulting syllables keep a vowel.
                whole_alpha = ''.join(part['text'][at].lower() for part, at in signs if part['text'][at].isalpha())
                cum = 0
                printed_cuts = []
                for p in word[:-1]:
                    cum += sum(c.isalpha() for c in p['text'])
                    if 0 < cum < len(whole_alpha):
                        printed_cuts.append(cum)
                for b in printed_cuts:
                    best_j = min(range(len(ends) - 1), key=lambda j: abs(ends[j] - b))
                    if 0 < abs(ends[best_j] - b) <= 2:
                        trial = list(ends)
                        trial[best_j] = b
                        bounds = [0] + trial
                        if all(bounds[k] < bounds[k + 1] and any(c in VOWELS for c in whole_alpha[bounds[k]:bounds[k + 1]])
                               for k in range(len(trial))):
                            ends = trial
            groups: list[list[tuple[dict, int]]] = [[] for _ in way]
            seen = 0
            for part, at in signs:
                seen += part['text'][at].isalpha()
                # a sign that is no letter stays with the letter before it
                groups[next((index for index, end in enumerate(ends) if seen <= end), len(way) - 1)].append((part, at))

            def edge(place: tuple[dict, int], right: int) -> float:
                part, at = place
                return part['x0'] + (part['x1'] - part['x0']) * (at + right) / max(1, len(part['text']))

            for index, group in enumerate(groups):
                found.append(dict(group[0][0], text=''.join(part['text'][at] for part, at in group),
                                  x0=edge(group[0], 0), x1=edge(group[-1], 1),
                                  join=True if index + 1 < len(groups) else word[-1]['join']))
                # 'cut': this syllable and the one before it are one piece of the page, as it was read, that the list
                # of words parted in two (scorereader.lyrics.ONE_NOTE asks the notes about it). A piece that the
                # mending changed is none ('ter-nal' at the start of a row, mended to 'e-ter-nal': the e has no
                # ink), and a piece that gives letters to a third syllable is none either.
                found[-1].pop('cut', None)
                if index and group and groups[index - 1]:
                    piece = group[0][0]
                    if (all(part is piece for part, _ in group) and all(part is piece for part, _ in groups[index - 1])
                            and not (index >= 2 and groups[index - 2] and groups[index - 2][-1][0] is piece)
                            and not (index + 1 < len(groups) and groups[index + 1] and groups[index + 1][0][0] is piece)
                            and piece['text'] == piece.get('read')):
                        found[-1]['cut'] = True
        else:
            found.extend(word)
        word = []
    return found


def _cuts(read: str, known: dict[str, int], fits: bool = False) -> list[int]:
    """Where a word that the list of words does not hold is parted into words that it holds: the places between
    its letters, or none. Two words of two letters or more come first; then, on a page that the list fits (`fits`:
    a list in another language holds an 'a' and an 'o' too), a word of one letter and a word, and then three
    words. The first of these that the list allows decides, and only when it allows one way."""
    total = sum(known.values())

    def mute(pieces: list[str]) -> bool:
        return bool(ENDS_VOWEL) and any(len(piece) > 1 and _mute(piece) for piece in pieces)

    def two(pieces: list[str], short: bool) -> bool:
        small = [piece for piece in pieces if len(piece) < ENDS[1]]
        if any(known.get(piece, 0) < ENDS[0] for piece in pieces) or bool(small) != short:
            return False
        return not small or (len(small) == 1 and len(small[0]) == 1 and known[small[0]] >= ENDS[3] * total
                             and all(len(piece) >= ENDS[2] for piece in pieces if piece is not small[0]))

    def more(pieces: list[str]) -> bool:
        return all(known.get(piece, 0) >= max(ENDS[0], THREE[0 if len(piece) > 2 else 1] * total) for piece in pieces)

    tiers = [(2, lambda pieces: two(pieces, False), False), (2, lambda pieces: two(pieces, True), True)]
    if THREE:
        tiers.append((3, more, True))
    for count, allowed, daring in tiers:
        if daring and not fits:
            break
        ways = [list(cuts) for cuts in itertools.combinations(range(1, len(read)), count - 1)
                if allowed([read[first:last] for first, last in zip((0,) + cuts, cuts + (len(read),))])]
        if ways:
            # (A way with a piece that holds no vowel counts as a way and is not taken: ENDS_VOWEL only takes cuts away.)
            if len(ways) == 1:
                chosen = ways[0]
            else:
                pairs = getattr(known, 'pairs', None) or frozenset()
                pair_ways = [
                    w for w in ways
                    if all((a, b) in pairs for a, b in zip(
                        [read[s:e] for s, e in zip([0, *w], [*w, len(read)])],
                        [read[s:e] for s, e in zip([0, *w], [*w, len(read)])][1:],
                    ))
                ]
                if len(pair_ways) == 1:
                    chosen = pair_ways[0]
                else:
                    ranked = sorted(
                        ways,
                        key=lambda w: min(known.get(read[s:e], 0) for s, e in zip([0, *w], [*w, len(read)])),
                        reverse=True,
                    )
                    top_c = min(known.get(read[s:e], 0) for s, e in zip([0, *ranked[0]], [*ranked[0], len(read)]))
                    nxt_c = min(known.get(read[s:e], 0) for s, e in zip([0, *ranked[1]], [*ranked[1], len(read)]))
                    chosen = ranked[0] if top_c >= 10 * max(1, nxt_c) else None
            if chosen is not None and not mute([read[first:last] for first, last in zip([0, *chosen], [*chosen, len(read)])]):
                return chosen
            return []
    return []


def _ends(syllables: list[dict], known: dict[str, int], fits: bool = False, carried: str = '') -> list[dict]:
    """Sets where the words end by the list of words. Tesseract reads the line of a held syllable as a hyphen
    ('Thy-church'), it reads two words that stand close as one ('thelord'), and it misses a hyphen here and there
    ('re joice'). A word that the list does not hold is parted at the one place, at a hyphen or between two letters,
    where the list holds the words on both sides, or (`fits`: on a page in the list's language) at two places ('mercyonus'). Two words in a row are joined where the list holds them as one
    word and does not hold one of them alone. `carried`: the letters of the word that the row before leaves open (see
    ENDS_CARRIED)."""
    found: list[dict] = []
    word: list[dict] = []
    for number, syllable in enumerate(syllables):
        word.append(dict(syllable))
        if syllable['join'] and number + 1 < len(syllables):
            continue
        places = [(part, at) for part in word for at, sign in enumerate(part['text']) if sign.isalpha()]
        read = ''.join(part['text'][at] for part, at in places).lower()
        label = LABEL and number + 1 == len(word) and len(word) == 1 and word[0]['text'].rstrip().endswith(':') \
            and word[0]['text'][:1].isupper()
        going = bool(ENDS_CARRIED and carried and not found and known.get(carried + read, 0) >= ENDS[0])
        cuts = _cuts(read, known, fits) if known.get(read, 0) < ENDS[0] and not label and not going else []
        if len(cuts) == 1:
            c_at = cuts[0]
            tail_s = read[c_at:]
            # Never split a doubled trailing 1-letter vowel inside the same OCR token (e.g. 'iaa' -> 'ia'+'a' from 'ia.').
            if len(tail_s) == 1 and places[c_at - 1][0] is places[c_at][0] and read[c_at] == read[c_at - 1]:
                cuts = []
            # Never split an OCR-corrupted hyphenated choral word into a rare tail (e.g. 'mysticicy' -> 'mystic'+'icy')
            # when the unsplit word is within 1-2 edits of a high-frequency choral word.
            elif len(word) >= 2 and known.get(tail_s, 0) <= 30 and (read[:c_at], tail_s) not in (getattr(known, 'pairs', None) or ()):
                if any(known.get(k, 0) >= 100 and abs(len(k) - len(read)) <= 1 and _edit_dist(read, k, 2) <= 2
                       for k in known if len(k) >= 6 and k[:3] == read[:3]):
                    cuts = []
        for at in reversed(cuts):
            part, place = places[at]
            before = places[at - 1][0]
            if before is not part:
                before['join'] = False
            else:
                text, wide = part['text'], (part['x1'] - part['x0']) / max(1, len(part['text']))
                second = dict(part, text=text[place:], x0=part['x0'] + wide * place)
                part.update(text=text[:place], x1=part['x0'] + wide * place, join=False)
                word.insert(next(n for n, other in enumerate(word) if other is part) + 1, second)
        found.extend(word)
        word = []
    words, now = [], []
    for syllable in found:
        now.append(syllable)
        if not syllable['join']:
            words.append(now)
            now = []

    def holds(parts: list[dict]) -> bool:
        return known.get(''.join(sign for part in parts for sign in part['text'].lower() if sign.isalpha()), 0) >= ENDS[0]

    for first, second in zip(words, words[1:]):
        if first[-1]['text'][-1] not in STOPS and holds(first + second) and not (holds(first) and holds(second)):
            first[-1]['join'] = True
    return found


_RUNS: list = [None, frozenset(), 0]


def _odd(word: str, known: dict[str, int]) -> int:
    """How many runs of three letters of a word no word of the list holds (see MEND_ODD). '^' stands before the
    word and '$' after it."""
    if _RUNS[0] is not known:
        _RUNS[:] = [known, frozenset(text[at:at + 3] for held in known for text in ('^' + held + '$',)
                                    for at in range(len(text) - 2)), max(known.values(), default=0)]
    text = '^' + word + '$'
    return sum(text[at:at + 3] not in _RUNS[1] for at in range(len(text) - 2))


def _mend_twin(syllables: list[dict], known: dict[str, int], mended: list | None = None) -> list[dict]:
    """Mends a word that the list does not hold where two letters that touch were read as one (see MEND_TWIN): the
    word becomes the one word of the list that has the two letters at one such place. `mended` takes each word that
    was mended, as it was read."""
    found: list[dict] = []
    word: list[dict] = []
    for number, syllable in enumerate(syllables):
        word.append(dict(syllable))
        if syllable['join'] and number + 1 < len(syllables):
            continue
        places = [(part, at) for part in word for at, sign in enumerate(part['text']) if sign.isalpha()]
        read = ''.join(part['text'][at] for part, at in places).lower()
        found.extend(word)
        word = []
        if len(read) < 3 or read in known:
            continue
        meant = {(at, two) for one, two in MEND_TWIN for at in range(len(read))
                 if read.startswith(one, at) and known.get(read[:at] + two + read[at + len(one):], 0) >= MEND[1]}
        if not meant and TWIN_S and len(read) > 3 and read.endswith('s') and read[:-1] not in known:
            stem = read[:-1]      # a plural whose singular the list holds (see TWIN_S)
            meant = {(at, two) for one, two in MEND_TWIN for at in range(len(stem))
                     if stem.startswith(one, at) and known.get(stem[:at] + two + stem[at + len(one):], 0) >= MEND[1]}
        if len(meant) != 1:
            continue
        (at, two), = meant
        part, place = places[at]
        text = part['text']
        part['text'] = text[:place] + (two.upper() if text[place].isupper() else two) + text[place + 1:]
        if mended is not None:
            mended.append(read)
    return found


def _mend_pair(syllables: list[dict], known: dict[str, int], mended: list | None = None, carried: str = '') -> list[dict]:
    """Joins two words side by side that the list does not hold into the one word of the list that they are with
    one letter read otherwise (see MEND_PAIR). `mended` takes each such pair, as it was read. The second word of
    a row that goes on from the word that the row before leaves open (`carried`) is no piece of such a pair: a
    mark before it is stray ink (see MEND_REST_STRAY)."""
    words: list[list[dict]] = [[]]
    for number, syllable in enumerate(syllables):
        words[-1].append(dict(syllable))
        if not syllable['join'] and number + 1 < len(syllables):
            words.append([])

    def letters(parts: list[dict]) -> list[tuple[dict, int]]:
        return [(part, at) for part in parts for at, sign in enumerate(part['text']) if sign.isalpha()]

    for first, second in zip(words, words[1:]):
        places = letters(first) + letters(second)
        read = ''.join(part['text'][at] for part, at in places).lower()
        one, other = (''.join(part['text'][at] for part, at in letters(parts)).lower() for parts in (first, second))
        if not one or not other or len(read) < MEND_PAIR or first[-1]['join'] or second[-1]['join'] \
                or read in known or (not MEND_PAIR_RARE and (one in known or other in known)):
            continue
        if MEND_REST_STRAY and carried and first is words[0] and len(other) >= MEND_BEFORE and carried + other in known:
            continue
        meant = {read[:at] + sign + read[at + 1:]: at for at in range(len(read)) for sign in ABC if sign != read[at]}
        meant = {new: at for new, at in meant.items() if known.get(new, 0) >= MEND[1]}
        if len(meant) != 1:
            continue
        (new, at), = meant.items()
        if max(known.get(one, 0), known.get(other, 0)) * (MEND_PAIR_RARE or 0) > known[new]:
            continue          # a piece that the list holds is a word, unless the whole is far more common
        if at == len(read) - 1:
            continue          # the end of a word changes in the language itself (see MEND)
        part, place = places[at]
        text = part['text']
        part['text'] = text[:place] + (new[at].upper() if text[place].isupper() else new[at]) + text[place + 1:]
        first[-1]['join'] = True
        if mended is not None:
            mended.append(read)
    return [part for parts in words for part in parts]


def _leads(carried: str, pieces: list[str], known: dict[str, int]) -> bool:
    """Whether the first syllables of a word (`pieces`: its syllables as they were read) make a word of the list
    with the letters of the word that the row before leaves open (`carried`; see MEND_REST)."""
    if len(carried) < MEND_BEFORE:
        return False
    lead = ''
    for piece in pieces[:-1]:
        lead += ''.join(sign for sign in piece.lower() if sign.isalpha())
        if len(lead) >= MEND_BEFORE and carried + lead in known:
            return True
    return False


def _carried_on(row: list[dict], known: dict[str, int], carried: str) -> int:
    """The letters of the first word of a row where that word is no word of the list and goes on from the word
    that the row before leaves open (`carried`), as MEND_REST_FIT counts them; 0 otherwise."""
    if not (MEND_REST_FIT and MEND_BEFORE and carried and row):
        return 0
    first = _read_words(row)[0]
    read = ''.join(sign for part in first for sign in part['text'].lower() if sign.isalpha())
    if not read or read in known:
        return 0
    if (MEND_REST and _leads(carried, [part['text'] for part in first], known)) or (MEND_REST_FIT > 1 and carried + read in known):
        return len(read)
    return 0


def _stray_before(row: list[dict], known: dict[str, int], carried: str) -> list[dict]:
    """A row without its first word, where that word is short, Tesseract is not sure of it, and the word after it
    goes on from the word that the row before leaves open (`carried`; see MEND_REST_STRAY)."""
    words = _read_words(row)
    if len(words) < 2 or len(words[0]) != 1 or words[0][0]['join']:
        return row
    first = ''.join(sign for sign in words[0][0]['text'].lower() if sign.isalpha())
    after = ''.join(sign for part in words[1] for sign in part['text'].lower() if sign.isalpha())
    if (len(first) > MEND_REST_STRAY[0] or words[0][0].get('sure', 0.0) >= MEND_REST_STRAY[1] or carried + first in known
            or len(after) < MEND_BEFORE):
        return row
    if carried + after in known or (MEND_REST and _leads(carried, [part['text'] for part in words[1]], known)):
        return row[1:]
    return row


def _begins(known: dict[str, int], letters: str) -> int:
    """How often the list of words parts a word after these letters (see MEND_HEAD)."""
    return (getattr(known, 'heads', None) or {}).get(letters, 0)


def _framed(carried: str, parts: list[dict], known: dict[str, int]) -> str | None:
    """The letters between the piece that the row before leaves open and the last syllable of the first word of a row,
    where the word has two syllables, the list holds one word only in that frame and Tesseract is not sure of the
    first syllable (MEND_FRAME)."""
    if len(parts) != 2 or parts[-1]['join'] or parts[0].get('sure', 0.0) >= MEND[2]:
        return None
    read, tail = (''.join(sign for sign in part['text'].lower() if sign.isalpha()) for part in parts)
    if len(carried) < MEND_FRAME[0] or len(tail) < MEND_FRAME[1] or not read:
        return None
    meant = {word[len(carried):len(word) - len(tail)] for word, count in known.items()
             if count >= MEND[1] and len(word) > len(carried) + len(tail) and word.startswith(carried) and word.endswith(tail)
             and abs(len(word) - len(carried) - len(tail) - len(read)) <= MEND_FRAME[2]}
    between = meant.pop() if len(meant) == 1 else None
    return between if between != read else None        # read as the list has it: nothing to mend


def _mend(syllables: list[dict], known: dict[str, int], mended: list | None = None,
          agreed: frozenset[str] | set[str] = frozenset(), alike=None, carried: str = '',
          first_file: bool = True) -> list[dict]:
    """Mends the words that the list of words does not hold. Tesseract reads a letter of a word wrongly here and
    there ('tnose', 'orlent', 'trinty'); the hymns of one church use the same words again and again, and the list
    tells which word was meant. A word is the syllables that hyphens join. Only letters count: capitals, commas and
    apostrophes stay as they were read. A word that the list holds is never changed, nor a word in `agreed` (a
    word that another reading of the row holds too, see SECOND), and a letter that is a whole
    syllable is never taken away (it is a word of its own whose hyphen was read wrongly: 'O-joy'). A vowel that is
    missing between two syllables becomes a syllable of its own ('Trin-ty' is 'Trin-i-ty'), unless the syllable
    before it has no vowel yet ('Gl-ry' is 'Glo-ry'). `mended` takes each word that was mended, as it was read.
    `carried` are the letters of the word that the row before leaves open (see MEND_BEFORE). `first_file`: the
    reading is one of the first language file (see MEND_NEAR)."""
    found: list[dict] = []
    word: list[dict] = []
    ahead = ''
    for number, syllable in enumerate(syllables):
        word.append(dict(syllable))
        if syllable['join'] and number + 1 < len(syllables):
            continue
        places = [(part, at) for part in word for at, sign in enumerate(part['text']) if sign.isalpha()]
        read = ''.join(part['text'][at] for part, at in places).lower()
        sure = min(part.get('sure', 0.0) for part in word)
        found.extend(word)
        parts, word = word, []
        before, ahead = ahead, read
        if MEND_BEFORE and carried and len(found) == len(parts) and read and read not in known and read not in agreed:
            # The first word of the row with the piece that the row before leaves open.
            if carried + read in known:
                continue
            rest = {(at, read[:at] + sign + read[at + 1:]) for at in range(len(read)) for sign in ABC
                    if sign != read[at] and known.get(carried + read[:at] + sign + read[at + 1:], 0) >= MEND[1]}
            if len(rest) == 1 and sure < MEND[2] and min(len(carried), len(read)) >= MEND_BEFORE:
                (at, new), = rest
                part, place = places[at]
                text = part['text']
                part['text'] = text[:place] + (new[at].upper() if text[place].isupper() else new[at]) + text[place + 1:]
                if mended is not None:
                    mended.append(read)
                continue
            between = _framed(carried, parts, known) if MEND_FRAME else None
            if between:
                text = parts[0]['text']
                first = next(at for at, sign in enumerate(text) if sign.isalpha())
                last = max(at for at, sign in enumerate(text) if sign.isalpha())
                capitals = sum(sign.isupper() for sign in text)       # a row in capitals stays in capitals
                between = between.upper() if capitals > max(1, sum(sign.islower() for sign in text)) \
                    else between.capitalize() if text[first].isupper() else between
                parts[0]['text'] = text[:first] + between + text[last + 1:]
                if mended is not None:
                    mended.append(read)
                continue
            if MEND_REST and _leads(carried, [part['text'] for part in parts], known):
                continue          # 'car-' and 'ry-ing': 'carry'
        if len(read) < MEND[0] or read in known or read in agreed:
            continue
        odd = _odd(read, known) if MEND_ODD or MEND_OFTEN else 0
        firm = (sure >= MEND[2] or (alike is not None and read in alike())) and not (MEND_ODD and odd >= MEND_ODD)
        if firm and (not MEND_OFTEN or parts[-1]['join']):     # a word that goes on in the next row is not whole
            continue
        near = set()
        for at in range(len(read) + 1):
            near.update((at, 'more', read[:at] + sign + read[at:]) for sign in ABC)
            if at < len(read):
                near.add((at, 'less', read[:at] + read[at + 1:]))
                near.update((at, 'other', read[:at] + sign + read[at + 1:]) for sign in ABC if sign != read[at])
        meant = {new: (at, how) for at, how, new in sorted(near, reverse=True) if known.get(new, 0) >= MEND[1]}
        after = ''        # the letters of the next word
        for other in syllables[number + 1:]:
            after += ''.join(sign for sign in other['text'].lower() if sign.isalpha())
            if not other['join']:
                break
        if len(meant) > 1 and MEND_NEAR and first_file and not firm and getattr(known, 'pairs', None):
            both = [new for new in meant if (before, new) in known.pairs and (new, after) in known.pairs]
            if len(both) == 1:
                meant = {both[0]: meant[both[0]]}
        if len(meant) != 1:
            continue
        (new, (at, how)), = meant.items()
        if MEND_OPEN and parts[-1]['join'] and how == 'more' and at == len(read):
            continue
        if MEND_HEAD and parts[-1]['join'] and _begins(known, read) >= max(1, _begins(known, new)):
            continue              # the word goes on in the next row, and the list parts a word so
        last = at >= len(read) - 1 + (how == 'more')
        if MEND_S and last and ((how == 'less' and read[-1] == 's') or (how == 'more' and new[-1] == 's')):
            continue
        often = bool(MEND_OFTEN) and known[new] >= MEND_OFTEN[0] * _RUNS[2]
        if often and parts[-1]['join']:
            often = False
        if often:
            # A piece of a word whose hyphen was not read ('glori ous') is no misread word.
            often = before + read not in known and read + after not in known
        if firm and not often and not (odd and not last and known[new] >= MEND_OFTEN[1] * _RUNS[2]):
            continue
        if last and sure >= MEND[3] and not often:
            continue
        if how == 'less' and last and sure >= 85.0 and number == len(syllables) - 1 \
                and read in (getattr(known, 'heads', None) or ()) \
                and (not getattr(known, 'pairs', None) or not before or (before, new) not in known.pairs):
            continue
        part, place = places[min(at, len(places) - 1)]
        text = part['text']
        if how == 'more' and at > 0 and at < len(places):
            prev_part = places[at - 1][0]
            if prev_part is not part and (
                prev_part['text'].rstrip().endswith(("'", '’')) or text.lstrip().startswith(("'", '’'))
            ):
                # Do not invent an extra syllable across an explicit printed poetic apostrophe elision (e.g. hon'-ra-ble).
                continue
        if how == 'more' and sure >= 80.0 and any(
            re.search(r"[A-Za-z]['’][A-Za-z]", p['text']) for p in parts
        ):
            # Do not expand high-confidence explicit poetic contractions (e.g. pray'rs -> pray'ers, ev'ry -> every).
            continue
        if mended is not None and (how != 'less' or sum(sign.isalpha() for sign in text) > 1):
            mended.append(read)
        if how == 'less':
            if sum(sign.isalpha() for sign in text) > 1:
                part['text'] = text[:place] + text[place + 1:]
            continue
        sign = new[at].upper() if text[place].isupper() and (how == 'other' or text.isupper()) else new[at]
        if how == 'other':
            part['text'] = text[:place] + sign + text[place + 1:]
        elif at == len(places):
            part['text'] = text[:place + 1] + sign + text[place + 1:]
        elif at and places[at - 1][0] is not part and sign.lower() in VOWELS:
            before, last = places[at - 1]
            if any(other.lower() in VOWELS for other in before['text']):
                between = dict(before, text=sign, x0=before.get('x1', 0.0), x1=part.get('x0', 0.0), join=True)
                found.insert(len(found) - len(parts) + next(n for n, other in enumerate(parts) if other is part), between)
            else:
                before['text'] = before['text'][:last + 1] + sign + before['text'][last + 1:]
        else:
            part['text'] = text[:place] + sign + text[place:]
    return found


def _no_dashes(crop: np.ndarray, top: float, bottom: float, first: int) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """The picture of a row of few words without its dashes, and the columns of each dash in the page (see
    FEW_DASHES). `top` and `bottom` are the band's edges in the picture, which begins at the page's column `first`."""
    if crop.size == 0:
        return crop, []
    high = max(1.0, bottom - top)
    flat, narrow, wide, upper, lower = FEW_DASHES
    count, _, stats, _ = cv2.connectedComponentsWithStats((crop < 128).astype(np.uint8), connectivity=8)
    out, dashes = crop, []
    for label in range(1, count):
        x, y, w, h = stats[label][:4]
        if h <= flat * high and narrow * high <= w <= wide * high and upper * high <= y + h / 2 - top <= lower * high:
            if out is crop:
                out = crop.copy()
            out[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2] = 255
            dashes.append((float(first + x), float(first + x + w)))
    return out, sorted(dashes)


def _dashed(words: list[tuple[str, float, float, float]], dashes: list[tuple[float, float]]) -> list[tuple[str, float, float, float]]:
    """A reading of a row without its dashes, with a hyphen between two words that a dash stood between (see
    FEW_DASHES)."""
    out = []
    for at, word in enumerate(words):
        out.append(word)
        if at + 1 < len(words):
            between = [dash for dash in dashes if word[2] <= (dash[0] + dash[1]) / 2 <= words[at + 1][1]]
            if between and any(sign.isalpha() for sign in word[0]) and any(sign.isalpha() for sign in words[at + 1][0]):
                out.append(('-', between[0][0], between[-1][1], 90.0))
    return out


def _no_held(crop: np.ndarray, top: float, bottom: float) -> np.ndarray:
    """The picture of a row without the lines of held syllables. `top` and `bottom` are the band's edges in the
    picture. Tesseract reads such a line as a row of signs, and the word beside it wrongly."""
    high = bottom - top
    if crop.size == 0 or high <= 0:
        return crop
    ink = (crop < 128).astype(np.uint8)
    long = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(3, int(HELD[0] * high))), np.uint8))
    count, labels, boxes, _ = cv2.connectedComponentsWithStats(long, connectivity=8)
    out = crop
    for label in range(1, count):
        left, upper, wide, tall = boxes[label][:4]
        over = ink[max(0, upper - int(0.6 * high)):max(0, upper - 2), left:left + wide]
        if tall <= max(2.0, HELD[1] * high) and abs(upper + tall / 2 - bottom) <= HELD[2] * high \
                and (over.size == 0 or over.any(axis=0).mean() <= 0.15):     # no letters stand on it
            if out is crop:
                out = crop.copy()
            out[max(0, upper - 3):upper + tall + 3, max(0, left - 3):left + wide + 3] = 255     # with its pale rim
    return out


def _no_cross(crop: np.ndarray, around: np.ndarray, down: int, top: float, bottom: float, space: float) -> np.ndarray:
    """The picture of a row without the ink that crosses it (see CROSS). `around` is the page around the picture,
    which begins `down` rows under its top; `top` and `bottom` are the band's edges in the picture. An upright
    stroke that is longer than a letter, or that comes in over the edge of `around` (a bar line, a stem), goes
    outside the band; inside the band it goes where it runs through the whole band and on at both sides, or where
    no other ink hangs on it. A letter that a stem touches keeps every stroke. And a slur, which is long, bent and
    thin where it runs, goes but for the letters that hang on it."""
    high = bottom - top
    if crop.size == 0 or around.size == 0 or high <= 0:
        return crop
    ink = (around < 128).astype(np.uint8)
    rows = ink.shape[0]
    first, last = max(0, int(top) + down), min(rows, int(bottom) + down + 1)
    grow = int(max(0.0, CROSS[4] * space - high) / 2)          # a low band holds the small letters only
    first, last = max(down, first - grow), min(down + crop.shape[0], last + grow)
    reach = int(max(CROSS[2] * high, CROSS[1] * space)) | 1
    padded = np.pad(ink, ((reach, reach), (0, 0)))
    upright = cv2.morphologyEx(padded, cv2.MORPH_OPEN, np.ones((reach, 1), np.uint8))[reach:-reach]
    from_top = np.cumprod(ink, axis=0, dtype=np.uint8)
    from_top[:, from_top.sum(axis=0) <= down] = 0
    from_bottom = np.cumprod(ink[::-1], axis=0, dtype=np.uint8)[::-1].copy()
    from_bottom[:, from_bottom.sum(axis=0) <= rows - down - crop.shape[0]] = 0
    upright = upright | from_top | from_bottom
    mask = upright.copy()
    mask[first:last] = 0
    if upright[first:last].any():
        inside = np.ascontiguousarray(upright[first:last])
        other = ink[first:last] & (1 - inside)
        edge = int(CROSS[3] * space)
        count, labels, boxes, _ = cv2.connectedComponentsWithStats(inside, connectivity=8)
        for label in range(1, count):
            left, upper, wide, tall = boxes[label][:4]
            piece = labels[upper:upper + tall, left:left + wide] == label
            through = (tall >= last - first and first - edge >= 0 and last - 1 + edge < rows
                       and upright[first - edge, left:left + wide].any() and upright[last - 1 + edge, left:left + wide].any())
            if not through:
                grown = cv2.dilate((labels == label).astype(np.uint8), np.ones((3, 5), np.uint8))
                if (grown & other).any():
                    continue                               # a letter hangs on it: the stem that touches a letter
            mask[first + upper:first + upper + tall, left:left + wide][piece] = 1
    # Full-height braces/brackets and slightly tilted/gapped inter-staff barlines, plus rim-intruding notation
    # fragments that extend outside the crop without entering the letter band [first, last].
    crop_end = down + crop.shape[0]
    edge = int(CROSS[3] * space)
    ink_v = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))
    count_f, labels_f, boxes_f, _ = cv2.connectedComponentsWithStats(ink_v, connectivity=8)
    for label in range(1, count_f):
        left, upper, wide, tall = boxes_f[label][:4]
        if upper + tall <= down or upper >= crop_end:
            continue
        # Rim-intruding top/bottom fragments (slur arcs, clef tails, stems) wholly outside the letter band [first, last].
        if (upper <= max(0, down - 2) and upper + tall <= max(down, first - 2)) \
                or (upper + tall >= min(rows, crop_end + 2) and upper >= min(crop_end, last + 2)):
            piece = labels_f[upper:upper + tall, left:left + wide] == label
            mask[upper:upper + tall, left:left + wide][piece] = 1
            continue
        # Full-height component spanning the entire `around` window (system brace '{', bracket '[', tilted barline).
        if upper == 0 and upper + tall == rows and first - edge >= 0 and last + edge <= rows:
            sub = labels_f[:, left:left + wide] == label
            if wide <= 0.9 * space:
                band_rows = sub[first:last]
                row_widths = band_rows.sum(axis=1)
                if row_widths.size == 0 or int(row_widths.max()) <= max(3, int(round(0.65 * space))):
                    mask[:, left:left + wide][sub] = 1
                    continue
            # Tilted/broken barline touching a letter inside [first, last]: trace the narrow stroke between
            # the above-band and below-band barline stubs without erasing the hanging letter.
            above_sub = sub[:max(1, first - edge)]
            below_sub = sub[min(rows - 1, last + edge):]
            a_cols = np.flatnonzero(above_sub.any(axis=0))
            b_cols = np.flatnonzero(below_sub.any(axis=0))
            if a_cols.size > 0 and b_cols.size > 0:
                a_w = int(a_cols[-1] - a_cols[0] + 1)
                b_w = int(b_cols[-1] - b_cols[0] + 1)
                a_x = float(left) + float(a_cols.mean())
                b_x = float(left) + float(b_cols.mean())
                if a_w <= 0.45 * space and b_w <= 0.45 * space and abs(a_x - b_x) <= 0.45 * space:
                    mask[:first, left:left + wide][sub[:first]] = 1
                    mask[last:, left:left + wide][sub[last:]] = 1
                    half_w = max(1, int(round(max(a_w, b_w) / 2.0)))
                    span = max(1, last - first)
                    for r in range(first, last):
                        t = (r - first) / span
                        cx = int(round(a_x + t * (b_x - a_x)))
                        c0, c1 = max(0, cx - half_w), min(ink.shape[1], cx + half_w + 1)
                        mask[r, c0:c1] |= ink[r, c0:c1]
    # A slur: one thin stroke in each column, over a long way, and it rises or falls. The upright strokes are
    # taken away first, but for the ink of a stroke that lies between other ink (where the slur crosses a bar line).
    rest = ink & (1 - upright)
    wide_gap = int(CROSS[8] * space) | 1
    rest = np.ascontiguousarray(rest | (upright & cv2.morphologyEx(np.pad(rest, ((0, 0), (wide_gap, wide_gap))), cv2.MORPH_CLOSE,
                                                                  np.ones((1, wide_gap), np.uint8))[:, wide_gap:-wide_gap]))
    thin = CROSS[7] * space
    count, labels, boxes, _ = cv2.connectedComponentsWithStats(rest, connectivity=8)
    for label in range(1, count):
        left, upper, wide, tall = boxes[label][:4]
        if upper + tall <= down or upper >= down + crop.shape[0] or wide < CROSS[5] * high:
            continue                                   # not in the picture; a letter, a word, a dash
        if upper <= 0 or upper + tall >= rows:
            upper, tall = down, crop.shape[0]          # it hangs on the staff: what the picture shows of it
        piece = labels[upper:upper + tall, left:left + wide] == label
        ink_in = piece.sum(axis=0)
        strokes = (np.diff(np.pad(piece.astype(np.int8), ((1, 0), (0, 0))), axis=0) > 0).sum(axis=0)
        line = (ink_in > 0) & (ink_in <= thin) & (strokes == 1)
        if line.sum() < CROSS[5] * high:
            continue
        middle = (piece * np.arange(tall)[:, None]).sum(axis=0)[line] / ink_in[line]
        if np.percentile(middle, 95) - np.percentile(middle, 5) < CROSS[6] * high:
            continue                                   # a level line: the line of a held syllable, a row of dashes
        mask[upper:upper + tall, left:left + wide][piece & line[None, :]] = 1
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))[down:down + crop.shape[0]]     # with its pale rim
    if not mask.any():
        return crop
    out = crop.copy()
    out[mask > 0] = 255
    return out


def _stroke(ink: np.ndarray) -> float:
    """How thick the upright strokes of a piece of a row are: the median of its runs of ink along the rows, in px."""
    runs = []
    for line in ink:
        edges = np.flatnonzero(np.diff(np.concatenate(([0], line.astype(np.int8), [0]))))
        runs.extend((edges[1::2] - edges[::2]).tolist())
    return float(np.median(runs)) if runs else 0.0


def _unread(words: list[tuple[str, float, float, float]], grey: np.ndarray, band: dict) -> list[tuple[int, int]]:
    """The letters of a row that a reading left out (see UNREAD): the columns of each piece of ink between two words
    of the reading that is as wide and as high as a letter of the row, ends with the row, stands apart from both
    words and has strokes as thick as the row's letters."""
    if not UNREAD:
        return []
    least, most, share, over, under, apart, slim, fat = UNREAD
    top, bottom = max(0, int(band['top'])), int(band['bottom'])
    high = max(1, bottom - top)
    usual = None
    found = []
    # A bar line that was read as a stroke covers no letter: its box can begin in one.
    words = [word for word in words if word[0].strip('|')]
    spans = [
        (max(0, int(before) + 1), min(grey.shape[1], int(after)), True)
        for (_, _, before, _), (_, after, _, _) in zip(words, words[1:])
    ]
    if words and int(band.get('x1', 0)) > int(words[-1][2]) + 1:
        spans.append((max(0, int(words[-1][2]) + 1), min(grey.shape[1], int(band['x1'])), False))
    for first, last, is_mid in spans:
        if last - first < (least + (2 if is_mid else 1) * apart) * high:
            continue
        columns = (grey[top:bottom + 1, first:last] < 128).any(axis=0)
        edges = np.flatnonzero(np.diff(np.concatenate(([0], columns.astype(np.int8), [0]))))
        for begin, end in zip(edges[::2].tolist(), edges[1::2].tolist()):
            if not least * high <= end - begin <= most * high or begin < apart * high or (is_mid and last - first - end < apart * high):
                continue
            piece = grey[:, first + begin:first + end] < 128
            rows = piece.any(axis=1)
            if rows[top:bottom + 1].mean() < share:
                continue
            up, down = top, min(bottom, len(rows) - 1)
            while up > 0 and rows[up - 1]:
                up -= 1
            while down + 1 < len(rows) and rows[down + 1]:
                down += 1
            if top - up > over * high or down - bottom > under * high:
                continue
            if usual is None:
                usual = _stroke(grey[top:bottom + 1, max(0, int(words[0][1])):min(grey.shape[1], int(words[-1][2]) + 1)] < 128)
            thick = _stroke(piece[up:down + 1])
            if usual > 0 and slim * usual <= thick <= fat * usual:
                found.append((first + begin, first + end - 1))
    return found


def _lone_i(words: list[tuple[str, float, float, float]], grey: np.ndarray, band: dict) -> list[tuple[str, float, float, float]]:
    """The word I that Tesseract read as a stroke. A '|' that stands alone between two words is a bar line, a line
    by hand or the letter I. The letter is as high as the row's capitals (its ink begins near the top of the band
    or over it and ends at the foot of the band) and as thick as the strokes of the row's letters; a bar line goes
    on over the row, and a line by hand or a dashed line is a hairline."""
    if not LONE_I or len(words) < 3:
        return words
    top, bottom = int(band['top']), int(band['bottom'])
    high = max(1, bottom - top)
    found = list(words)
    usual = None
    for number in range(1, len(words) - 1):
        text, left, right, sure = words[number]
        if text != '|' or not all(any(sign.isalpha() for sign in words[other][0]) for other in (number - 1, number + 1)):
            continue
        first, last = max(0, int(left)), min(grey.shape[1], int(right) + 1)
        box = grey[:, first:last] < 128
        rows = box.any(axis=1)
        middle = (top + bottom) // 2
        if last <= first or not 0 <= middle < len(rows) or not rows[middle]:
            continue
        up = down = middle
        while up > 0 and rows[up - 1]:
            up -= 1
        while down + 1 < len(rows) and rows[down + 1]:
            down += 1
        if not (-LONE_I[0] * high <= top - up < LONE_I[1] * high and abs(down - bottom) <= LONE_I[2] * high):
            continue
        if usual is None:
            begin, end = max(0, int(words[0][1])), min(grey.shape[1], int(words[-1][2]) + 1)
            usual = _stroke(grey[max(0, top):bottom + 1, begin:end] < 128)
        thick = float(np.median(box[up:down + 1].sum(axis=1)))
        if usual > 0 and LONE_I[3] * usual <= thick <= LONE_I[4] * usual:
            found[number] = ('I', left, right, sure)
    return found


def _four_a(words: list[tuple[str, float, float, float]], grey: np.ndarray, band: dict) -> list[tuple[str, float, float, float]]:
    """The letter a that Tesseract read as a 4 where the stem of a note runs into its top (see FOUR_A): a lone 4
    between two words whose box holds the small bowl of an a low in the band."""
    if not FOUR_A or len(words) < 3:
        return words
    top, bottom = int(band['top']), int(band['bottom'])
    high = max(1, bottom - top)
    found = list(words)
    for number in range(1, len(words) - 1):
        text, left, right, sure = words[number]
        if text.strip('\'"‘’“”(') != '4' or not any(any(sign.isalpha() for sign in word[0]) for word in words[:number]) \
                or not any(any(sign.isalpha() for sign in word[0]) for word in words[number + 1:]):
            continue
        first, last = max(0, int(left)), min(grey.shape[1], int(right) + 1)
        upper, lower = max(0, top - high), min(grey.shape[0], bottom + high // 2 + 1)
        if last - first < 3 or lower - upper < 3 or right - left > FOUR_A[2] * high:
            continue
        paper = (grey[upper:lower, first:last] >= 128).astype(np.uint8)
        count, _, stats, middles = cv2.connectedComponentsWithStats(paper, connectivity=4)
        for label in range(1, count):
            x, y, wide, tall, area = (int(value) for value in stats[label])
            if x > 0 and y > 0 and x + wide < paper.shape[1] and y + tall < paper.shape[0] and area >= 4 \
                    and middles[label][1] + upper - top >= FOUR_A[0] * high and area <= FOUR_A[1] * high * high:
                found[number] = (text.replace('4', 'a'), left, right, sure)
                break
    return found


def _system_bar_xs(grey: np.ndarray, upper: dict, lower: dict, space: float) -> list[float]:
    """Finds x-coordinates of solid or dashed system-spanning barlines crossing between `upper` and `lower` staves."""
    h, w = grey.shape
    x0 = max(0, int(min(upper['x0'], lower['x0']) - 0.5 * space))
    x1 = min(w, int(max(upper['x1'], lower['x1']) + 0.5 * space))
    u0, u1 = max(0, int(round(upper['rows'][0]))), min(h, int(round(upper['rows'][4])) + 1)
    l0, l1 = max(0, int(round(lower['rows'][0]))), min(h, int(round(lower['rows'][4])) + 1)
    if x1 <= x0 or u1 <= u0 or l1 <= l0 or l0 <= u1:
        return []
    ink_u = (grey[u0:u1, x0:x1] < 128).mean(axis=0)
    ink_l = (grey[l0:l1, x0:x1] < 128).mean(axis=0)
    ink_g = (grey[u1:l0, x0:x1] < 128)
    # Max in a 5px horizontal window handles slight scan skew between upper and lower staves.
    k5 = np.ones((1, 5), np.uint8)
    u_near = cv2.dilate(ink_u[None, :].astype(np.float32), k5)[0]
    l_near = cv2.dilate(ink_l[None, :].astype(np.float32), k5)[0]
    g_frac = ink_g.mean(axis=0) if ink_g.size else np.zeros(x1 - x0, dtype=np.float32)
    # Solid system-spanning barline: strong vertical fill in both staves + substantial fill in the gap.
    solid = (u_near >= 0.78) & (l_near >= 0.78) & (g_frac >= 0.45)
    # Dashed system-spanning barline: vertical runs in both staves + >= 3 separate dashes across the gap.
    cand_dash = (u_near >= 0.28) & (l_near >= 0.28) & (g_frac >= 0.16) & (g_frac <= 0.75) & (~solid)
    dashed = np.zeros_like(solid)
    if cand_dash.any() and ink_g.shape[0] >= 12:
        for col in np.flatnonzero(cand_dash):
            # Collapse 3px neighborhood to catch slightly tilted dashed barlines.
            c0, c1 = max(0, col - 1), min(ink_g.shape[1], col + 2)
            strip = ink_g[:, c0:c1].any(axis=1).astype(np.int8)
            transitions = int((np.diff(np.concatenate(([0], strip, [0]))) == 1).sum())
            # Require thin isolated dashes (flanks mostly paper so we never match dense text/stems).
            flank_l = float(ink_g[:, max(0, col - 4):max(1, col - 1)].mean()) if col >= 2 else 0.0
            flank_r = float(ink_g[:, min(ink_g.shape[1] - 1, col + 2):min(ink_g.shape[1], col + 5)].mean()) if col + 2 < ink_g.shape[1] else 0.0
            if transitions >= 3 and flank_l <= 0.14 and flank_r <= 0.14:
                dashed[col] = True
    bar_cols = solid | dashed
    xs: list[float] = []
    start = None
    for idx, flag in enumerate(list(bar_cols) + [False]):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            width_run = idx - start
            if width_run <= max(4, int(round(0.55 * space))):
                xs.append(float(x0) + (start + idx - 1) / 2.0)
            start = None
    return xs


def _is_barline_token(text: str, left: float, right: float, grey: np.ndarray, band: dict) -> bool:
    """Returns True when a single-character vertical-stroke token ('I','l','i','|','!','1','t','[',']','{','}','Ι','І') sits on a barline."""
    alpha = ''.join(sign for sign in text.lower() if sign.isalpha())
    bare_tok = text.strip(STOPS + '\'"‘’“”()[]{}')
    is_vert_tok = (len(alpha) == 1 and alpha in ('i', 'l', 't', 'j', 'ι', 'і')) or bare_tok in ('|', '!', '1', 'I', 'l', 'i', '[', ']', '{', '}', '/', 'Ι', 'І') or text.strip() in ('[', ']', '{', '}')
    if not is_vert_tok:
        return False
    b_top, b_bot = int(band['top']), int(band['bottom'])
    high = max(1, b_bot - b_top)
    first, last = max(0, int(left)), min(grey.shape[1], int(right) + 1)
    if last <= first or (right - left) > 1.35 * high:
        return False
    bar_xs = band.get('bar_xs') or ()
    space = float(band.get('space') or high)
    if bar_xs and any(first - 0.25 * space <= bx <= last + 0.25 * space for bx in bar_xs):
        return True
    ext = int(round(0.60 * high))
    top_ext, bot_ext = max(0, b_top - ext), min(grey.shape[0], b_bot + ext)
    if bot_ext > b_bot and b_top > top_ext:
        c0, c1 = max(0, first - 2), min(grey.shape[1], last + 3)
        sub = (grey[top_ext:bot_ext, c0:c1] < 128).astype(np.uint8)
        closed = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8))
        above_len = b_top - top_ext
        below_start = b_bot - top_ext
        col_all = closed.mean(axis=0)
        col_up = closed[:above_len].mean(axis=0) if above_len > 0 else np.zeros(c1 - c0)
        col_dn = closed[below_start:].mean(axis=0) if below_start < closed.shape[0] else np.zeros(c1 - c0)
        if float(col_all.max()) >= 0.85 or bool(((col_up >= 0.65) & (col_dn >= 0.65)).any()):
            return True
        if (right - left) <= 0.65 * high:
            any_row = closed.any(axis=1)
            if float(any_row.mean()) >= 0.88 and float(any_row[:above_len].mean()) >= 0.70 \
                    and float(any_row[below_start:].mean()) >= 0.70:
                return True
    return False


def _no_solid(words: list[tuple[str, float, float, float]], grey: np.ndarray, band: dict) -> list[tuple[str, float, float, float]]:
    """The words of a line without those that are solid ink or system-spanning barlines (see SOLID)."""
    b_top, b_bot = int(band['top']), int(band['bottom'])
    high = max(1, b_bot - b_top)
    room = int(round(SOLID[2] * high))
    top, bottom = max(0, b_top - room), min(grey.shape[0], b_bot + room)
    bar_xs = band.get('bar_xs') or ()
    space = float(band.get('space') or high)
    found = []
    for text, left, right, sure in words:
        first, last = max(0, int(left)), min(grey.shape[1], int(right) + 1)
        alpha = ''.join(sign for sign in text.lower() if sign.isalpha())
        if len(alpha) >= 2 and last > first and bottom > top \
                and ((grey[top:bottom, first:last] < 128).mean(axis=0) > SOLID[1]).mean() >= SOLID[0]:
            continue
        if _is_barline_token(text, left, right, grey, band):
            continue
        if (bar_xs and len(alpha) <= 2 and float(sure) < 40.0
                and sum(left - 0.25 * space <= bx <= right + 0.25 * space for bx in bar_xs) >= 2):
            continue
        # Peel leading/trailing vertical barline brackets/strokes glued onto a word ('|and', '[στὴ', '-[στὴ', 'στηΙ', 'death}').
        _bar_lead_chars = ('I', 'l', '|', '[', ']', '{', '}', '/')
        if len(text) >= 2 and text.startswith(tuple(j + b for j in JOINS for b in ('[', ']', '{', '}', '|', '/'))):
            step = (right - left) / len(text)
            found.append((text[0], left, left + step, sure))
            text, left = text[2:], left + 2 * step
            if not text:
                continue
        near_l = bool(bar_xs) and any(abs(left - bx) <= 0.32 * space for bx in bar_xs)
        near_r = bool(bar_xs) and any(abs(right - bx) <= 0.32 * space for bx in bar_xs)
        while len(text) >= 3 and (
            (near_l and text[0] in _bar_lead_chars + ('Ι', 'І', 'Ἰ') and text[1].isalpha())
            or (text[0] in ('[', ']', '{', '}', '|') and text[1].isalpha())
        ):
            step = (right - left) / len(text)
            text, left = text[1:], left + step
        while len(text) >= 3 and (
            (near_r and text[-1] in ('|', '[', ']', '{', '}', '/', 'Ι', 'І') and text[-2].isalpha())
            or (text[-1] in ('[', ']', '{', '}', '|') and text[-2].isalpha())
        ):
            step = (right - left) / len(text)
            text, right = text[:-1], right - step
        # Strip barline bracket immediately preceding trailing stop punctuation ('death}.' -> 'death.').
        if len(text) >= 4 and text[-1] in STOPS and text[-2] in ('[', ']', '{', '}', '|') and text[-3].isalpha():
            text = text[:-2] + text[-1]
        # Strip an interior curly/square/pipe barline artifact flanked by letters inside a single word ('tram{pling' -> 'trampling').
        if len(text) >= 5 and any(c in '{}[]|' for c in text[1:-1]):
            cleaned_bar = []
            for ci, ch in enumerate(text):
                if ch in ('{', '}') and 0 < ci < len(text) - 1 and text[ci - 1].isalpha() and text[ci + 1].isalpha():
                    continue
                if ch in ('[', ']', '|') and near_l and 0 < ci < len(text) - 1 and text[ci - 1].isalpha() and text[ci + 1].isalpha():
                    continue
                cleaned_bar.append(ch)
            text = ''.join(cleaned_bar)
        if text:
            found.append((text, left, right, sure))
    return found


def _bow_from(line: np.ndarray, middle: np.ndarray, high: float, through: int | None = None) -> tuple[int, int] | None:
    """The first bow in the columns of a piece of a row (see BOW), from its first column to the column after its last:
    `line` says which columns hold one thin stroke, `middle` its row there. `through`: only a bow that runs through
    this column counts."""
    start = None
    for column, lined in enumerate([*line, False]):
        # One stroke: its middle moves little from a column to the next (a hyphen beside the end of a slur is not).
        goes = lined and (start is None or abs(float(middle[column] - middle[column - 1])) <= BOW[6] * high)
        if start is not None and not goes:
            rows = middle[start:column]
            if column - start >= BOW[0] * high and float(rows.max() - rows.min()) >= BOW[2] * high \
                    and (through is None or start <= through < column):
                return start, column
            start = None
        if lined and start is None:
            start = column
    return None


def _no_bow(words: list[tuple[str, float, float, float]], grey: np.ndarray, band: dict,
            known: dict[str, int]) -> list[tuple[str, float, float, float]]:
    """The words of a row without what was read from a bow (see BOW): a word without the letters that were read from
    a bow behind it, and no hyphen that is a piece of a bow."""
    high = band['bottom'] - band['top']
    wide = [(right - left) / len(text) for text, left, right, sure in words if sure >= BOW[3] and len(text) > 1]
    if high <= 0 or not wide:
        return words
    usual = float(np.median(wide))
    room = int(BOW[5] * high)
    upper, lower = max(0, int(band['top']) - room), min(grey.shape[0], int(band['bottom']) + room + 1)

    def strokes(first: int, last: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The columns that hold one thin stroke, the row of the ink's middle in each column, the columns with ink."""
        ink = (grey[upper:lower, first:last] < 128).astype(np.int8)
        thick = ink.sum(axis=0)
        count = (np.diff(np.pad(ink, ((1, 0), (0, 0))), axis=0) > 0).sum(axis=0)
        return ((count == 1) & (thick <= BOW[1] * high),
                (ink * np.arange(ink.shape[0])[:, None]).sum(axis=0) / np.maximum(1, thick), thick > 0)

    found = []
    for text, left, right, sure in words:
        first, last = max(0, round(left)), min(grey.shape[1], round(right) + 1)
        if text and all(sign in JOINS for sign in text):
            # A hyphen is short and level. A stroke that goes on past it and rises or falls is a bow. The dash is the
            # bow where its box holds no other ink: a true hyphen that a slur comes close to stands beside the bow.
            begin = max(0, first - int(high))
            line, middle, inked = strokes(begin, min(grey.shape[1], last + int(high)))
            bow = _bow_from(line, middle, high, (first + last) // 2 - begin)
            other = inked[first - begin:last - begin].copy()
            if bow is not None:
                other[max(0, bow[0] - (first - begin)):max(0, bow[1] - (first - begin))] = False
            if bow is None or other.any():
                found.append((text, left, right, sure))
            continue
        found.append((text, left, right, sure))
        places = [at for at, sign in enumerate(text) if sign.isalpha()]
        read = ''.join(text[at] for at in places).lower()
        if len(read) < 2 or sure >= BOW[3] or read in known or last - first < BOW[0] * high:
            continue
        line, middle, _ = strokes(first, last)
        bow = _bow_from(line, middle, high)
        if bow is None or bow[0] < 1 or int((~line[bow[0]:]).sum()) >= usual:
            continue          # (letters stand after the bow too: two words that were read as one)
        cut = bow[0]
        letters = grey[int(band['top']):int(band['bottom']) + 1, first:first + cut] < 128
        if letters.any(axis=1).mean() < BOW[7]:
            continue          # (no letters of the row before the bow: stray ink that was read as a short word)
        count = cut / max(1.0, usual)
        heads = [number for number in range(1, len(read))
                 if abs(number - count) <= BOW[4] and known.get(read[:number], 0) >= MEND[1]
                 and (read[:number] in ('a', 'i', 'o') if number == 1 else not _mute(read[:number]))]
        if len(heads) != 1:
            continue
        found[-1] = (text[:places[heads[0] - 1] + 1], left, float(first + cut), sure)
    return found


def _words_row(words: list[tuple[str, float, float, float]]) -> bool:
    """Whether a line of text is a row of words: how sure Tesseract is of its letters, each letter counted once."""
    if ROW is None:
        return True
    letters = [(sum(sign.isalpha() for sign in text), sure) for text, _, _, sure in words]
    count = sum(number for number, _ in letters)
    return count > 0 and sum(number * sure for number, sure in letters) / count >= ROW


def _is_dynamic_only(row: list[dict]) -> bool:
    """Whether a row consists solely of musical dynamic/tempo/expression markings."""
    if not row:
        return False
    toks = [''.join(c for c in s['text'].lower() if c.isalpha()) for s in row]
    toks = [t for t in toks if t]
    if not toks:
        return False
    if all(t in _DYNAMIC_TOKENS for t in toks) and any(t in _STRICT_MUSICAL for t in toks):
        return True
    if len(toks) <= 4 and not any(s.get('join') for s in row) \
            and toks[-1] in ('p', 'pp', 'ppp', 'f', 'ff', 'fff', 'mf', 'mp', 'fp', 'sfz', 'cresc', 'dim', 'rit') \
            and sum(len(t) <= 1 or t in _STRICT_MUSICAL for t in toks) >= len(toks) - 1:
        return True
    return False


def _lyric_sane(words: list[tuple[str, float, float, float]], row: list[dict],
                min_chars: int = 4, min_vowel_words: int = 1) -> bool:
    """Rejects musical expression/tempo/dynamic markings and consonant/punctuation garbage."""
    if not row or _is_dynamic_only(row):
        return False
    toks = [''.join(c for c in s['text'].lower() if scripts.is_lyric_letter(c)) for s in row]
    toks = [t for t in toks if t]
    if not toks:
        return False
    total_alpha = sum(len(t) for t in toks)
    if total_alpha < min_chars:
        return False
    word_toks = [
        ''.join(c for p in w for c in p['text'].lower() if scripts.is_lyric_letter(c))
        for w in _read_words(row)
    ]
    syl_vowel_toks = [t for t in toks if len(t) >= 2 and scripts.has_vowel_or_abjad(t)]
    word_vowel_toks = [t for t in word_toks if len(t) >= 2 and scripts.has_vowel_or_abjad(t)]
    if max(len(word_vowel_toks), len(syl_vowel_toks)) < min_vowel_words:
        return False
    raw_non_bar = sum(
        sum(1 for c in w[0].strip('|') if not unicodedata.category(c).startswith('M') and c != '\u0640')
        for w in words if w[0].strip('|')
    )
    if raw_non_bar > 0 and total_alpha < 0.45 * raw_non_bar:
        return False
    return True


def _alpha_len(row: list[dict]) -> int:
    return sum(sign.isalpha() for s in row for sign in s.get('text', ''))


def _row_sure(row: list[dict]) -> float:
    letters = [(sum(sign.isalpha() for sign in s.get('text', '')), float(s.get('sure', 0.0))) for s in row]
    total = sum(n for n, _ in letters)
    return sum(n * c for n, c in letters) / total if total else 0.0


def _resize_scaled(src: np.ndarray, scale: float) -> np.ndarray:
    """Scales `src` by `scale`, clamping target width/height to >= 1 to avoid OpenCV empty-dsize errors."""
    if src.size == 0:
        return src
    h, w = src.shape[:2]
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    if w * scale >= 1.0 and h * scale >= 1.0:
        return cv2.resize(src, None, fx=scale, fy=scale, interpolation=interp)
    dw = max(1, int(round(w * scale)))
    dh = max(1, int(round(h * scale)))
    return cv2.resize(src, (dw, dh), interpolation=interp)


def _enhance_crop(src: np.ndarray, tall: int, band_height: float, mode: str) -> np.ndarray:
    """Applies lazy pre-OCR enhancement (CLAHE or Otsu+despeckle) to a crop scaled to `tall`."""
    if src.size == 0:
        return src
    scale = tall / max(1.0, band_height)
    if mode == 'clahe':
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(src)
        return _resize_scaled(clahe, scale)
    scaled = _resize_scaled(src, scale)
    _, otsu = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    count, lbl, stats, _ = cv2.connectedComponentsWithStats((otsu == 0).astype(np.uint8), connectivity=8)
    if count > 1:
        drop = np.zeros(count, dtype=bool)
        drop[1:] = stats[1:, cv2.CC_STAT_AREA] < 6
        otsu[drop[lbl]] = 255
    return otsu


def _text_row(words: list[tuple[str, float, float, float]], grey: np.ndarray, band: dict,
              known: dict[str, int], mend: bool = True, alone: bool = False, mending: bool = True,
              agreed: frozenset[str] | set[str] = frozenset(), alike=None, short=None,
              first_file: bool = True, ways: dict[str, tuple[str, ...]] | None = None,
              is_lyricnet: bool = False) -> tuple[list[dict], float, bool]:
    """What one reading of a row gives: its syllables, how well the reading fits, and whether the list of words
    holds each of its words. The fit is the number of letters in words that the list holds, and among readings
    that are level there, or with no list, how sure Tesseract is of the letters. `alone`: the reading is a second
    look at a row that no reading of the picture as it is took for a row of words; it is tested as a row that
    Tesseract is not sure of. The reading of a row of few words (band['few'], words.SPARSE) must hold only words of
    the list."""
    if SOLID and not is_lyricnet:
        words = _no_solid(words, grey, band)
    unsure = alone or not _words_row(words)       # alone: no reading of the picture as it is gave a row of words
    letters = [(sum(scripts.is_lyric_letter(sign) for sign in text), sure) for text, _, _, sure in words]
    count = sum(number for number, _ in letters)
    sure = sum(number * sure for number, sure in letters) / count if count else 0.0
    abjad_words = (
        sum(1 for t, _, _, _ in words if scripts.is_abjad_text(t) and sum(scripts.is_lyric_letter(c) for c in t) >= 2)
        if (not known or not mend) else 0
    )
    if unsure or band.get('few'):
        if known and mend:
            if not ROW_HELD:
                return [], -1.0, False
        else:
            min_s = 12.0 if abjad_words >= 2 else 30.0
            min_few_s = 16.0 if abjad_words >= 2 else 35.0
            if sure < min_s or (band.get('few') and sure < min_few_s):
                return [], -1.0, False
    stray = False
    if CLEF and band.get('clef') is not None:
        # After the row is judged as a row of words and how sure Tesseract is of it is taken: a stray word that
        # goes must not make its reading look surer than the others (see CLEF).
        carried_c = (band.get('carried') or '').lower()
        sp_c = float(band.get('space', 0.0))
        staff_x0 = band['clef'][1] - CLEF[0] * sp_c if sp_c > 0 else band['clef'][0]
        keep = []
        for idx_w, word in enumerate(words):
            alpha_w = ''.join(sign for sign in word[0].lower() if sign.isalpha())
            in_clef = word[2] <= band['clef'][1] and word[1] >= band['clef'][0]
            nxt_tok = next((w[0] for w in words[idx_w + 1:] if any(c.isalpha() for c in w[0])), '')
            nxt_alpha = ''.join(sign for sign in nxt_tok.lower() if sign.isalpha())
            nxt_join = idx_w + 1 < len(words) and all(c in JOINS for c in words[idx_w + 1][0])
            is_hyph_open = (word[0].rstrip().endswith('-') or nxt_join) and bool(nxt_alpha)
            hyph_valid = is_hyph_open and bool(known) and (
                (alpha_w + nxt_alpha) in known
                or (alpha_w + nxt_alpha) in (getattr(known, 'heads', None) or ())
                or (is_lyricnet and word[3] >= 85.0 and alpha_w in (getattr(known, 'heads', None) or ()))
            )
            oov_edge = (idx_w == 0 and mend and known and len(alpha_w) == 2 and not hyph_valid
                        and alpha_w not in known and not (carried_c and carried_c + alpha_w in known))
            # A leading 1-letter artifact sitting in the left margin/clef/brace region (before the first note):
            # - strictly left of staff x0 (voice label 'S'/'A'/'T'/'B'), OR
            # - inside clef box with low confidence <= 55 ('I,' from brace/barline), OR
            # - lowercase 'o' from the treble clef curl right before a capitalized lyric word ('o Vir-gin').
            in_margin = sp_c > 0 and word[2] <= staff_x0 + 0.15 * sp_c
            in_curl = sp_c > 0 and word[2] <= staff_x0 + 3.8 * sp_c and word[1] >= band['clef'][0]
            lone_clef = (
                idx_w == 0 and len(alpha_w) == 1 and not word[0].endswith('-') and not nxt_join
                and bool(nxt_tok)
                and (
                    in_margin
                    or (in_clef and word[3] <= 55.0)
                    or (in_curl and alpha_w == 'o' and word[0].strip(STOPS) == 'o' and nxt_tok[:1].isupper())
                )
            )
            drop = (in_clef and len(alpha_w) >= CLEF[2] and (word[3] < CLEF[1] or oov_edge)) or lone_clef
            keep.append(not drop)
        words = [word for word, stays in zip(words, keep) if stays]
        stray = CLEF_WHOLE and not all(keep)
        letters = [pair for pair, stays in zip(letters, keep) if stays]
    if not is_lyricnet:
        if LONE_I:
            words = _lone_i(words, grey, band)
        if FOUR_A:
            words = _four_a(words, grey, band)
        if BOW and known and mend:
            words = _no_bow(words, grey, band, known)
        if CUT:
            words = _cut_wide(words, grey, band, bool(known) and mend)
    def reading(short) -> tuple[list[dict], float, bool, bool]:
        syl_meta: dict = {}
        row = _syllables(words, known, band['bottom'] - band['top'], band.get('carried', '') if MEND_BEFORE else '', short, meta=syl_meta)
        spared = any(syllable.get('spared') for syllable in row)
        for syllable in row:
            syllable['read'] = syllable['text']         # the piece as it was read (see 'cut' in _parted)
        if not known or not mend:
            if _is_dynamic_only(row):
                return [], -1.0, False, spared
            if unsure or band.get('few'):
                lettered = [text for (text, _, _, _), (number, _) in zip(words, letters) if number]
                if band.get('few'):
                    if len(lettered) == 1 and lettered[0].endswith(':'):
                        return [], -1.0, False, spared
                    if not _lyric_sane(words, row, min_chars=3, min_vowel_words=1):
                        if not (len(lettered) == 1 and count == 2 and sure >= 75.0
                                and words[0][0].rstrip().endswith(('.', '!', '?'))
                                and scripts.has_vowel_or_abjad(lettered[0])):
                            return [], -1.0, False, spared
                    alphas_few = [''.join(c for c in s['text'] if scripts.is_lyric_letter(c)) for s in row]
                    alphas_few = [a for a in alphas_few if a]
                    if alphas_few and max(len(a) for a in alphas_few) <= 2 and min(float(s.get('sure', 0.0)) for s in row) < 55.0:
                        return [], -1.0, False, spared
                elif ROW is None or sure >= ROW or abjad_words >= 2:
                    need_v = 2 if (alone and len(words) > 2) else 1
                    if not _lyric_sane(words, row, min_chars=4, min_vowel_words=need_v):
                        return [], -1.0, False, spared
                else:
                    toks3 = [''.join(c for c in s['text'].lower() if scripts.is_lyric_letter(c)) for s in row]
                    if not _lyric_sane(words, row, min_chars=6, min_vowel_words=2) \
                            or sum(len(t) >= 3 and scripts.has_vowel_or_abjad(t) for t in toks3) < 2:
                        return [], -1.0, False, spared
            return row, sure, False, spared
        if _is_dynamic_only(row):
            return [], -1.0, False, spared
        if ENDS:
            row = _ends(row, known, mend, band.get('carried', '') if MEND_BEFORE else '')
            if SOLID:
                # Drop barline 'I'/'l' tokens that Tesseract glued onto an adjacent word ('IHo-ly' -> 'I', 'Ho-ly')
                # and _ends() just peeled off.
                row = [
                    syl for idx_s, syl in enumerate(row)
                    if syl.get('join') or (idx_s > 0 and row[idx_s - 1].get('join'))
                    or not _is_barline_token(syl['text'], syl['x0'], syl['x1'], grey, band)
                ]
        if MEND_REST_STRAY and MEND_BEFORE and mend and band.get('carried'):
            row = _stray_before(row, known, band['carried'])
        mended: list[str] = []
        if MEND and mend and mending:
            if MEND_TWIN:
                row = _mend_twin(row, known, mended)
            if MEND_PAIR:
                row = _mend_pair(row, known, mended, band.get('carried', '') if MEND_BEFORE else '')
            row = _mend(row, known, mended, agreed, alike, band.get('carried', ''), first_file)
        held, total = _held(row, known)
        held_min = _held(row, known, ROW_HELD[2])[0]
        # Reject low-confidence notation-noise bands full of interior/stray punctuation (e.g. 'ar.t “lrrl. I"f o, .L; oft':‘')
        # that accidentally strip into short 2-3 letter words like 'art'/'if'/'oft' while having zero clean >=4-letter words.
        if row and sure < 58.0:
            raw_non_bar = sum(len(w[0].strip('|')) for w in words if w[0].strip('|'))
            alpha_tot = sum(sum(c.isalpha() for c in s['text']) for s in row)
            clean_long = sum(
                1 for w in _read_words(row)
                if len(''.join(c for p in w for c in p['text'].lower() if c.isalpha())) >= 4
                and ''.join(c for p in w for c in p['text'].lower() if c.isalpha()) in known
                and all(all(c.isalpha() or c in ".,;:!?'\"‘’“”-()" for c in p['text']) for p in w)
                and not any(re.search(r'[A-Za-z][.,;:!?\"‘’“”\\/<>][A-Za-z]', p['text']) for p in w)
            )
            weird_toks = sum(
                1 for s in row
                if re.search(r'[A-Za-z][.,;:!?\"‘’“”\\/<>0-9][A-Za-z]', s['text'])
                or sum(not c.isalpha() for c in s['text'].strip(".,;:!?'\"‘’“”-")) >= 1
            )
            if clean_long == 0 and (
                (raw_non_bar >= 10 and alpha_tot < 0.62 * raw_non_bar)
                or (len(row) >= 3 and weird_toks >= max(2, (len(row) + 1) // 2))
            ):
                return [], -1.0, False, spared
        if held_min == 0 and not _lyric_sane(words, row, min_chars=3, min_vowel_words=1):
            # Reject pure stem/barline garbage bands (e.g. "I' I3 I l l\ I") that have zero multi-letter
            # lexicon words and fail lyric sanity, while still allowing clean single-letter "O"/"I" lyrics.
            clean_one = (sure >= 70.0 and row and all(
                ''.join(c for c in s['text'].lower() if c.isalpha()) in ('o', 'i', 'a')
                and all(c.isalpha() or c in ",.!?;:'\"’“-" for c in s['text'].strip())
                for s in row
            ))
            if not clean_one:
                return [], -1.0, False, spared
        few_rescued = False
        lettered = [text for (text, _, _, _), (number, _) in zip(words, letters) if number]
        ultra_hyph = (
            sure >= 94.0 and total >= 5 and len(row) >= 3 and any(s.get('join') for s in row)
            and _lyric_sane(words, row, min_chars=5, min_vowel_words=1)
        )
        if band.get('few'):
            is_label = len(lettered) == 1 and lettered[0].endswith(':')
            if is_label:
                return [], -1.0, False, spared
            if mended or not 0 < total == held:
                if (mended and 0 < total == held and total >= 6 and len(row) >= 3
                        and any(s.get('join') for s in row) and sure >= 90.0) or ultra_hyph:
                    few_rescued = True
                # Sparse multi-word lyric row (e.g. "And to thy spi-rit." read as "Rnd o thy spi-vf."):
                # allow through only if >=3 words with >=1 confident known >=3-letter word AND post-mend
                # trigram+hyphenated recovery yields >=80% held letters (>=8) and >=2 distinct known words.
                r_words = _read_words(row)
                r_alphas = [''.join(c for p in w for c in p['text'].lower() if c.isalpha()) for w in r_words]
                pairs_f = getattr(known, 'pairs', None) or frozenset()
                has_conf_known = any(
                    len(a) >= 3 and a in known and min(p.get('sure', 0.0) for p in w) >= 65.0
                    for a, w in zip(r_alphas, r_words)
                ) or any(
                    (r_alphas[j], r_alphas[j + 1]) in pairs_f
                    and min(p.get('sure', 0.0) for p in r_words[j] + r_words[j + 1]) >= 35.0
                    for j in range(len(r_words) - 1)
                )
                if not few_rescued and mend and len(r_words) >= 3 and has_conf_known:
                    trial = [dict(s) for s in row]
                    if ways:
                        trial = _mend_hyphenated(trial, known, ways, carried=band.get('carried', ''))
                    if getattr(known, 'pairs', None):
                        trial = _mend_trigram(trial, known)
                    if ways:
                        trial = _mend_hyphenated(trial, known, ways, carried=band.get('carried', ''))
                    h_t, t_t = _held(trial, known)
                    known_w = {
                        ''.join(c for p in w for c in p['text'].lower() if c.isalpha())
                        for w in _read_words(trial)
                        if len(''.join(c for p in w for c in p['text'].lower() if c.isalpha())) >= 2
                        and ''.join(c for p in w for c in p['text'].lower() if c.isalpha()) in known
                    }
                    if t_t >= 8 and h_t >= 0.80 * t_t and len(known_w) >= 2:
                        row = trial
                        held, total = h_t, t_t
                        few_rescued = True
                if not few_rescued:
                    return [], -1.0, False, spared
        if unsure and not few_rescued and not ultra_hyph and not (
            (total >= ROW_HELD[1] and held_min >= ROW_HELD[0] * total)
            or (sure >= 30.0 and total >= 8 and held_min >= 0.40 * total)
            or (band.get('few') and total >= 4 and held == total and sure >= 70.0)
        ):
            return [], -1.0, False, spared
        going = _carried_on(row, known, band.get('carried', ''))
        # Penalize stray single-character non-word tokens (e.g. barlines/pencils read as 'l' or 't')
        # so clean readings beat noise-prefixed readings without penalizing valid OOV multi-letter words.
        stray_pen = sum(
            0.5 for w in _read_words(row)
            if len(w) == 1 and len(''.join(c for c in w[0]['text'].lower() if c.isalpha())) == 1
            and ''.join(c for c in w[0]['text'].lower() if c.isalpha()) not in known
        )
        # Never early-stop (whole=True) when a low-confidence/trailing token was dropped, when a carried
        # open word from the previous system wasn't completed, or when a 1-syllable word was erroneously hyphenated.
        not_whole = bool(syl_meta.get('dropped')) or few_rescued
        if not not_whole and band.get('carried') and row:
            c_l = ''.join(ch for ch in band['carried'].lower() if ch.isalpha())
            fw = _read_words(row)[0]
            f_a = ''.join(ch for p in fw for ch in p['text'].lower() if ch.isalpha())
            heads_k = getattr(known, 'heads', None) or {}
            if c_l and f_a and (c_l + f_a) not in known and (c_l + f_a) not in heads_k:
                not_whole = True
        if not not_whole and ways is not None:
            parted_w = getattr(ways, 'parted', set())
            for w_h in _read_words(row):
                if len(w_h) >= 2:
                    wh_a = ''.join(ch for p in w_h for ch in p['text'].lower() if ch.isalpha())
                    if wh_a in known and wh_a not in ways and wh_a not in parted_w:
                        not_whole = True
                        break
        return row, held + going + total * sure / 5000.0 - stray_pen, \
            0 < total == held and not (mended and MEND_WHOLE) and not stray and not not_whole, spared

    row, fit, whole, spared = reading(short)
    if spared:
        # A short word that stays because every reading of the row holds it (SURE_ALIKE) speaks for no reading: how
        # well this reading fits, whether it is whole and whether it is a row at all is asked without that word.
        plain, fit, whole, _ = reading(None)
        if not plain or not row:
            row = plain
    return row, fit, whole


def _sure(words: list[tuple[str, float, float, float]]) -> float:
    """How sure Tesseract is of the letters of a line of text, each letter counted once (of 100)."""
    letters = [(sum(sign.isalpha() for sign in text), sure) for text, _, _, sure in words]
    count = sum(number for number, _ in letters)
    return sum(number * sure for number, sure in letters) / count if count else 0.0


def _twin_row(first: list[dict], second: list[dict], upper: dict, lower: dict, grey: np.ndarray, space: float,
              band: tuple) -> list[dict]:
    """The syllables of one row that the page prints at two heights (see TWIN), from the readings of its two rows:
    `first` of the upper row, `second` of the lower one, whose band holds 'reach' (the columns of the letters of each
    row). The syllables of the second row take the band of the first (`band`)."""
    past, share, dark = TWIN
    start, end, low, high = lower['reach']
    if end < low:      # the upper row's letters stand at the left
        cut = (end + low) / 2
        own = ((start - past * space, min(end + past * space, cut)), (max(low - past * space, cut), high + past * space))
    else:
        cut = (high + start) / 2
        own = ((max(start - past * space, cut), end + past * space), (low - past * space, min(high + past * space, cut)))
    middle = (upper['bottom'] + lower['top']) / 2
    rows = ((int(upper['top']), int(min(upper['bottom'], middle)) + 1), (int(max(lower['top'], middle)), int(lower['bottom']) + 1))

    def upper_ink(syllable: dict) -> float:
        left, right = max(0, int(syllable['x0'])), int(syllable['x1']) + 1
        ink = [int((grey[top:bottom, left:right] < dark).sum()) for top, bottom in rows]
        return ink[0] / max(1, sum(ink))

    kept = []
    for which, row in enumerate((first, second)):
        for syllable in row:
            at = (syllable['x0'] + syllable['x1']) / 2
            if own[which][0] <= at <= own[which][1]:
                keep = True
            elif own[1 - which][0] <= at <= own[1 - which][1]:
                keep = False
            else:
                keep = (upper_ink(syllable) >= share) == (which == 0)
            if keep:
                kept.append(dict(syllable, band=band) if which else syllable)
    return sorted(kept, key=lambda syllable: syllable['x0'])


def _vowel_words(row: list[dict]) -> int:
    """Counts words in a row that have >= 2 alpha letters and at least one vowel."""
    count = 0
    for word in _read_words(row):
        letters = ''.join(sign for part in word for sign in part['text'].lower() if sign.isalpha())
        if len(letters) >= 2 and scripts.has_vowel_or_abjad(letters):
            count += 1
    return count


def _stray_first(rows: list[tuple[list[dict], float]], known: dict[str, int] | None = None) -> bool:
    """Whether the first of the rows under one staff is stray ink and the next one holds the words (see FIRST).
    Each row: its syllables, and how sure Tesseract is of the winning reading."""
    if not FIRST or len(rows) < 2:
        return False
    (first, sure), (second, other) = rows[:2]

    def letters(row: list[dict]) -> bool:
        return any(sign.isalpha() for syllable in row for sign in syllable['text'])

    def clean_one_letter_lyric(row: list[dict], conf: float) -> bool:
        if conf < 70.0:
            return False
        words = _read_words(row)
        if not words:
            return False
        alpha_words = [''.join(c for p in w for c in p['text'].lower() if c.isalpha()) for w in words]
        if not alpha_words or not all(t in ('o', 'i', 'a') for t in alpha_words):
            return False
        for s in row:
            txt = s['text'].strip()
            if not txt or not any(c.isalpha() for c in txt):
                return False
            if not all(c.isalpha() or c in ",.!?;:'\"’“-" for c in txt):
                return False
        return True

    if not letters(second):
        return False
    if not letters(first):
        return True
    if clean_one_letter_lyric(first, sure):
        return False
    # Never drop a genuine multi-word non-Latin Verse 1 lyric line (e.g. vowelized Arabic or degraded
    # Slavonic/Greek Verse 1 sitting directly above a higher-confidence English Verse 2).
    if not scripts.is_latin_only(' '.join(s.get('text', '') for s in first)) and _vowel_words(first) >= 3:
        return False
    # Never drop a genuine multi-word Verse 1 lyric line just because Tesseract gave lower confidence on
    # handwritten ink than LyricNet gave on Verse 2 (e.g. lamentations-stasis-1 Sys 2 & Sys 4).
    if known is not None:
        held_f, tot_f = _held(first, known, least=2)
        words_f = _read_words(first)
        known_w = sum(
            1 for w in words_f
            if len(''.join(c for p in w for c in p['text'].lower() if c.isalpha())) >= 2
            and ''.join(c for p in w for c in p['text'].lower() if c.isalpha()) in known
        )
        if known_w >= 3 and tot_f >= 8 and held_f >= 0.65 * tot_f:
            return False
    if sure < FIRST[0] and (other >= FIRST[1] or (other >= 65.0 and _vowel_words(second) >= 3)):
        return True
    if sure < 60.0 and other >= 80.0 and _vowel_words(first) <= 1 and len(first) >= 4 and _vowel_words(second) >= 4:
        return True
    return _vowel_words(first) == 0 and _vowel_words(second) >= 2


def _fits(rows: list[tuple[list[tuple[str, float, float, float]], dict]], grey: np.ndarray, known: dict[str, int]) -> bool:
    """Whether the list of words fits the page: the share of the letters of its rows (the words that Tesseract
    read, and the band of each row) that stand in words of the list. A page in another language than the list
    holds few of its words, and the list would mend its words into words of the list's language."""
    held = total = 0
    for words, band in rows:
        row = _text_row(words, grey, band, known, False)[0]
        some, letters = _held(row, known)
        held, total = held + some, total + letters
    return bool(MEND) and held >= MEND[4] * total


def _poetic_known(raw_text: str, alpha: str, known: dict[str, int]) -> bool:
    """True when an elided poetic contraction (e.g. pray'rs, ev'ry, heav'n, pow'r, o'er) expands into `known`."""
    if not alpha or ("'" not in raw_text and "’" not in raw_text):
        return False
    low = raw_text.lower().replace("’", "'").strip(STOPS + '"\'“”')
    if low in ("o'er", "e'er", "ne'er"):
        return True
    if "'" in low:
        cand = ''.join(c for c in low.replace("'", "e") if c.isalpha())
        if len(cand) >= 4 and cand in known:
            return True
    return False


def _held(row: list[dict], known: dict[str, int], least: int = 1) -> tuple[int, int]:
    """How many letters of a row stand in words that the list of words holds (words of `least` letters or more),
    and how many letters the row has."""
    held = total = 0
    if not known:
        for syllable in row:
            total += sum(1 for sign in syllable['text'] if sign.isalpha())
        return held, total
    now = ''
    raw_now = ''
    heads = getattr(known, 'heads', None) or ()
    for number, syllable in enumerate(row):
        now += ''.join(sign for sign in syllable['text'].lower() if sign.isalpha())
        raw_now += syllable['text']
        if not syllable['join'] or number + 1 == len(row):
            total += len(now)
            if ((now in known or _poetic_known(raw_now, now, known)) and len(now) >= least) or (
                syllable['join'] and number + 1 == len(row) and len(now) >= max(3, least) and now in heads
            ):
                held += len(now)
            now = ''
            raw_now = ''
    return held, total


def _lacking(row: list[dict], known: dict[str, int]) -> set[str]:
    """The words of a reading that the list of words does not hold, by their letters."""
    if not known:
        return set()
    out = set()
    for word in _read_words(row):
        raw_w = ''.join(part['text'] for part in word)
        alpha_w = ''.join(sign for sign in raw_w.lower() if sign.isalpha())
        if alpha_w and alpha_w not in known and not _poetic_known(raw_w, alpha_w, known):
            out.add(alpha_w)
    return out


def _read_words(row: list[dict]) -> list[list[dict]]:
    """The words of a row: the syllables that hyphens join."""
    words: list[list[dict]] = [[]]
    for number, part in enumerate(row):
        words[-1].append(part)
        if not part['join'] and number + 1 < len(row):
            words.append([])
    return [word for word in words if word]


def _other_size(row: list[dict], others: list[list[dict]], known: dict[str, int]) -> list[dict]:
    """A word of the reading that was kept that the list of words does not hold, where the reading at another size
    holds a word of the list at the same place, is that word (see OTHER_SIZE)."""
    share, least = OTHER_SIZE

    def letters(word: list[dict]) -> str:
        return ''.join(sign for part in word for sign in part['text'].lower() if sign.isalpha())

    found: list[dict] = []
    words_os = _read_words(row)
    heads_os = getattr(known, 'heads', None) or ()
    for idx_w, word in enumerate(words_os):
        text = letters(word)
        raw_w = ''.join(part['text'] for part in word)
        choice = None
        if text and text not in known and not _poetic_known(raw_w, text, known):
            left, right = word[0]['x0'], word[-1]['x1']
            is_tail_head = (idx_w == len(words_os) - 1) and text in heads_os
            begins = _begins(known, text) if (MEND_HEAD and (word[-1]['join'] or is_tail_head)) else 0
            cur_sure_os = min(float(p.get('sure', 0.0)) for p in word)
            for other in others:
                for there in _read_words(other):
                    new = letters(there)
                    first, last = there[0]['x0'], there[-1]['x1']
                    other_sure_os = min(float(p.get('sure', 0.0)) for p in there)
                    if cur_sure_os >= 85.0 and other_sure_os < 40.0:
                        continue
                    need_share = 0.50 if ((len(text) == 1 and len(new) == 2 and known.get(new, 0) >= 50)
                                          or (len(text) == 2 and new in ('a', 'i', 'o'))) else share
                    one_vowel_fix = (
                        len(text) == 2 and len(word) == 1 and not word[0].get('join')
                        and len(there) == 1 and new in ('a', 'o') and new in text
                        and float(there[0].get('sure', 0.0)) >= 85.0
                    )
                    if (known.get(new, 0) >= least and (len(new) >= 2 or one_vowel_fix) and abs(len(new) - len(text)) <= 1
                            and text != new + 's' and not 0 < begins >= _begins(known, new)
                            and min(right, last) - max(left, first) >= need_share * max(right - left, last - first, 1e-6)
                            and (choice is None or known[new] > known[letters(choice)])):
                        choice = there
        if choice is not None:
            found.extend(dict(part) for part in choice[:-1])
            found.append(dict(choice[-1], join=word[-1]['join']))
        else:
            found.extend(word)
    return found


def _other_pair(row: list[dict], others: list[list[dict]], known: dict[str, int]) -> list[dict]:
    """A word of the reading that was kept that does not stand with both of its neighbours in the list's text,
    where another reading holds at the same place a word that does, is that word (see PAIR_OTHER)."""
    pairs = getattr(known, 'pairs', None) or frozenset()

    def letters(word: list[dict]) -> str:
        return ''.join(sign for part in word for sign in part['text'].lower() if sign.isalpha())

    words = _read_words(row)
    texts = [letters(word) for word in words]
    for number in range(1, len(words) - 1):
        text, before, after = texts[number], texts[number - 1], texts[number + 1]
        raw_n = ''.join(p['text'] for p in words[number])
        if not text or _poetic_known(raw_n, text, known) or ((before, text) in pairs and (text, after) in pairs):
            continue
        cur_sure = min(p.get('sure', 0.0) for p in words[number])
        no_pair = (before, text) not in pairs and (text, after) not in pairs
        left, right = words[number][0]['x0'], words[number][-1]['x1']
        meant: dict[str, list[dict]] = {}
        meant_one: dict[str, list[dict]] = {}
        for other in others:
            for there in _read_words(other):
                new = letters(there)
                first, last = there[0]['x0'], there[-1]['x1']
                if new != text and new in known \
                        and min(right, last) - max(left, first) >= PAIR_OTHER * max(right - left, last - first, 1e-6):
                    if (before, new) in pairs and (new, after) in pairs:
                        meant[new] = there
                    elif cur_sure < 25.0 and no_pair and min(p.get('sure', 0.0) for p in there) >= 70.0 \
                            and ((before, new) in pairs or (new, after) in pairs):
                        meant_one[new] = there
        chosen_map = meant if meant else meant_one
        if len(chosen_map) != 1:
            continue
        (new, there), = chosen_map.items()
        words[number] = [dict(part) for part in there[:-1]] + [dict(there[-1], join=words[number][-1]['join'])]
        texts[number] = new
    return [part for word in words for part in word]


def _open(row: list[dict], known: dict[str, int] | None = None) -> str:
    """The letters of the word that a row leaves open at its end (its last syllable has a hyphen,
    or its last word is an unhyphenated OOV prefix in `known.heads` at a clipped right margin), or ''."""
    if not row:
        return ''
    if not row[-1].get('join'):
        heads_o = getattr(known, 'heads', None) if known else None
        if not heads_o:
            return ''
        tail_w = _read_words(row)[-1]
        tail_a = ''.join(sign for p in tail_w for sign in p['text'].lower() if sign.isalpha())
        if len(tail_a) >= 2 and tail_a not in known and tail_a in heads_o:
            return tail_a
        return ''
    word = []
    for syllable in reversed(row):
        if word and not syllable.get('join'):
            break
        word.append(syllable['text'])
    res = ''.join(sign for text in reversed(word) for sign in text.lower() if sign.isalpha())
    # If preceding unhyphenated short syllables extend `res` into a known multi-syllable word head
    # (e.g. 'THE O TO-' -> 'theoto' from 'the-o-to-kos'), carry the full prefix across the break.
    heads = getattr(known, 'heads', None) if known else None
    if heads and len(word) < len(row):
        at = len(row) - len(word) - 1
        cur = res
        while at >= 0:
            prev_a = ''.join(c for c in row[at]['text'].lower() if c.isalpha())
            if not prev_a or len(prev_a) > 4:
                break
            cand = prev_a + cur
            if cand in heads:
                cur = cand
                at -= 1
            elif at > 0:
                prev2 = ''.join(c for c in row[at - 1]['text'].lower() if c.isalpha())
                if prev2 and (prev2 + cand) in heads:
                    cur = prev2 + cand
                    at -= 2
                else:
                    break
            else:
                break
        res = cur
    return res


def _other_before(row: list[dict], others: list[list[dict]], known: dict[str, int], carried: str) -> list[dict]:
    """The first word of the reading that was kept, where Tesseract is not sure of it and it is not the rest of the
    word that the row before leaves open, is the first word of another reading that is (see MEND_BEFORE), where
    the other readings begin with one such word only. That word can be longer than the first word of the row
    ('rec', 'a', 'tion' and 'rec-tion'): the words of the row in its columns go with the first."""

    def letters(word: list[dict]) -> str:
        return ''.join(sign for part in word for sign in part['text'].lower() if sign.isalpha())

    words = _read_words(row)
    if not words or carried + letters(words[0]) in known or min(part.get('sure', 0.0) for part in words[0]) >= MEND[2]:
        return row
    left, right = words[0][0]['x0'], words[0][-1]['x1']
    meant: dict[str, list[dict]] = {}
    for other in others:
        there = _read_words(other)
        if there and len(letters(there[0])) >= MEND_BEFORE and carried + letters(there[0]) in known \
                and min(right, there[0][-1]['x1']) > max(left, there[0][0]['x0']):
            meant[letters(there[0])] = there[0]
    if len(meant) != 1:
        return row
    (_, there), = meant.items()
    # The words of the row that lie in the columns of that word are pieces of it.
    after = [word for word in words[1:] if (word[0]['x0'] + word[-1]['x1']) / 2 > there[-1]['x1']]
    return [dict(part) for part in there[:-1]] + [dict(there[-1], join=words[0][-1]['join'] if len(after) == len(words) - 1 else there[-1]['join'])] \
        + [part for word in after for part in word]


_PAIR_INDEX: list = [None, {}, {}]
_WAYS_BY_LEN: list = [None, {}]


def _pair_maps(known: dict[str, int]) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    pairs = getattr(known, 'pairs', None) or frozenset()
    if _PAIR_INDEX[0] is pairs:
        return _PAIR_INDEX[1], _PAIR_INDEX[2]
    with _OCR_CACHE_LOCK:
        if _PAIR_INDEX[0] is not pairs:
            nxt_map: dict[str, set[str]] = {}
            prv_map: dict[str, set[str]] = {}
            for a, b in pairs:
                nxt_map.setdefault(a, set()).add(b)
                prv_map.setdefault(b, set()).add(a)
            _PAIR_INDEX[:] = [pairs, nxt_map, prv_map]
        return _PAIR_INDEX[1], _PAIR_INDEX[2]


def _ways_by_len(known: dict[str, int], ways: dict[str, tuple[str, ...]]) -> dict[int, list[tuple[str, tuple[str, ...]]]]:
    if _WAYS_BY_LEN[0] is ways:
        return _WAYS_BY_LEN[1]
    with _OCR_CACHE_LOCK:
        if _WAYS_BY_LEN[0] is not ways:
            by_len: dict[int, list[tuple[str, tuple[str, ...]]]] = {}
            for w_key, w_syls in ways.items():
                if len(w_syls) >= 2 and known.get(w_key, 0) >= 5:
                    by_len.setdefault(len(w_syls), []).append((w_key, w_syls))
            _WAYS_BY_LEN[:] = [ways, by_len]
        return _WAYS_BY_LEN[1]


def _edit_dist(a: str, b: str, max_d: int = 3) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_d:
        return max_d + 1
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * lb
        row_min = i
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            cur[j] = v
            if v < row_min:
                row_min = v
        if row_min > max_d:
            return max_d + 1
        prev = cur
    return prev[lb]


def _apply_case(orig: str, repl: str) -> str:
    places = [at for at, sign in enumerate(orig) if sign.isalpha()]
    if not places:
        return repl
    lead = orig[:places[0]]
    trail = ''.join(ch for ch in orig[places[-1] + 1:] if ch in '.,;:!?')
    all_up = len(places) > 1 and all(orig[at].isupper() for at in places)
    if all_up:
        body = repl.upper()
    elif orig[places[0]].isupper():
        body = repl.capitalize()
    else:
        body = repl
    return lead + body + trail


def _is_subseq(small: str, big: str) -> bool:
    it = iter(big)
    return all(ch in it for ch in small)


def _mend_hyphenated(row: list[dict], known: dict[str, int], ways: dict[str, tuple[str, ...]] | None,
                     carried: str = '') -> list[dict]:
    """Repairs multi-syllable hyphenated words corrupted by OCR using the bundled choral syllabifier and bigrams."""
    if not row or not ways:
        return row
    by_len = _ways_by_len(known, ways)
    pairs = getattr(known, 'pairs', None) or frozenset()
    nxt_map, prv_map = _pair_maps(known) if pairs else ({}, {})
    carried_l = ''.join(ch for ch in (carried or '').lower() if ch.isalpha())

    # 0. Drop or merge a stray single consonant (or medial 'y') sitting inside a hyphenated word
    #    (e.g. 'temp-ta-y tion' -> 'temp-ta-tion', 'A-n men' -> 'A-men', 'EARTH P-LY' -> 'EARTH-LY',
    #    '(sal+)va-t ion' -> 'va-tion', and end-of-row 'temp-ta- y' -> 'temp-ta-').
    cleaned_row: list[dict] = []
    i_r = 0
    while i_r < len(row):
        if i_r > 0 and cleaned_row and (cleaned_row[-1].get('join') or row[i_r].get('join')):
            cur_a = ''.join(ch for ch in row[i_r]['text'].lower() if ch.isalpha())
            if len(cur_a) == 1 and cur_a not in 'aeiou':
                p_start = len(cleaned_row) - 1
                while p_start > 0 and cleaned_row[p_start - 1].get('join'):
                    p_start -= 1
                pref = ''.join(ch for s in cleaned_row[p_start:] for ch in s['text'].lower() if ch.isalpha())
                pref_full = (carried_l + pref) if (p_start == 0 and carried_l) else pref
                # End-of-row stray single letter after an open hyphen (e.g. 'temp-ta- y' where 'tion' is on the next system).
                if i_r + 1 == len(row) and cleaned_row[-1].get('join') and not row[i_r].get('join') \
                        and (pref_full + cur_a) not in ways and known.get(pref_full + cur_a, 0) <= 2:
                    i_r += 1
                    continue
                if i_r + 1 < len(row):
                    s_end = i_r + 1
                    while s_end + 1 < len(row) and row[s_end].get('join'):
                        s_end += 1
                    suf = ''.join(ch for s in row[i_r + 1:s_end + 1] for ch in s['text'].lower() if ch.isalpha())
                    if suf and (known.get(pref_full + suf, 0) > 0 or known.get(pref + suf, 0) > 0):
                        cleaned_row[-1] = dict(cleaned_row[-1], join=True)
                        i_r += 1
                        continue
                    tail_match = (
                        cleaned_row[-1].get('join') and not row[i_r].get('join') and cur_a not in VOWELS
                        and suf and (pref + cur_a) not in ways
                        and any(
                            len(ws) >= 2 and ws[-2] == pref and ws[-1] == cur_a + suf
                            for wk, ws in ways.items() if known.get(wk, 0) >= 50
                        )
                    )
                    if suf and (known.get(pref_full + cur_a + suf, 0) > 0 or known.get(pref + cur_a + suf, 0) > 0 or tail_match):
                        a_p, b_p = row[i_r], row[i_r + 1]
                        comb = dict(a_p, text=a_p['text'] + b_p['text'], x1=b_p['x1'], join=b_p['join'])
                        cleaned_row[-1] = dict(cleaned_row[-1], join=True)
                        cleaned_row.append(comb)
                        i_r += 2
                        continue
                    # 3-syllable word whose middle syllable lost its vowel & trailing hyphen (e.g. 'glo- T fy' -> 'glo-ri-fy').
                    if cleaned_row[-1].get('join') and not row[i_r].get('join') and suf and suf not in known:
                        tri_hits = [
                            ws for wk, ws in ways.items()
                            if len(ws) == 3 and known.get(wk, 0) >= 100 and ws[0] == pref and ws[2] == suf
                        ]
                        if len(tri_hits) == 1:
                            mid_p = dict(row[i_r], text=_apply_case(row[i_r]['text'], tri_hits[0][1]), join=True)
                            cleaned_row[-1] = dict(cleaned_row[-1], join=True)
                            cleaned_row.append(mid_p)
                            i_r += 1
                            continue
            # Also handle 2-letter low-confidence middle syllable before OOV suffix (e.g. 'glo- RY(8) fy' -> 'glo-ri-fy').
            elif len(cur_a) == 2 and cleaned_row[-1].get('join') and not row[i_r].get('join') \
                    and row[i_r].get('sure', 0.0) < 25.0 and i_r + 1 < len(row):
                p_start = len(cleaned_row) - 1
                while p_start > 0 and cleaned_row[p_start - 1].get('join'):
                    p_start -= 1
                pref = ''.join(ch for s in cleaned_row[p_start:] for ch in s['text'].lower() if ch.isalpha())
                s_end = i_r + 1
                while s_end + 1 < len(row) and row[s_end].get('join'):
                    s_end += 1
                suf = ''.join(ch for s in row[i_r + 1:s_end + 1] for ch in s['text'].lower() if ch.isalpha())
                if pref and suf and suf not in known and (pref + cur_a + suf) not in known:
                    tri_hits = [
                        ws for wk, ws in ways.items()
                        if len(ws) == 3 and known.get(wk, 0) >= 100 and ws[0] == pref and ws[2] == suf
                        and _edit_dist(cur_a, ws[1], 1) == 1
                    ]
                    if len(tri_hits) == 1:
                        mid_p = dict(row[i_r], text=_apply_case(row[i_r]['text'], tri_hits[0][1]), join=True)
                        cleaned_row[-1] = dict(cleaned_row[-1], join=True)
                        cleaned_row.append(mid_p)
                        i_r += 1
                        continue
        cleaned_row.append(row[i_r])
        i_r += 1
    row = cleaned_row

    words = _read_words(row)
    alphas = [''.join(ch for p in w for ch in p['text'].lower() if ch.isalpha()) for w in words]

    # 0a. Rejoin row-start clipped first syllable (e.g. 'A(12) THER SON' -> 'FA-THER SON'),
    #     row-end/interior split 'Might I,(0)' -> 'Might-y,' when backed by ways & bigrams, and
    #     adjacent 3-syl + low-conf OOV tail matching a 4-syl liturgical word (e.g. 'AL-LE-LE AT-' -> 'AL-LE-LU-IA').
    if len(words) >= 3 and len(words[0]) == 1 and len(words[1]) == 1 \
            and alphas[0] == 'a' and words[0][0].get('sure', 0.0) < 40.0 \
            and alphas[1] and alphas[1] not in known:
        c2 = [
            (wk, ws) for wk, ws in by_len.get(2, [])
            if known.get(wk, 0) >= 200 and ws[1] == alphas[1]
            and ws[0].endswith(alphas[0]) and len(ws[0]) == 2 and (wk, alphas[2]) in pairs
        ]
        if len(c2) == 1:
            wk, ws = c2[0]
            row_up = words[1][0]['text'].isupper()
            words[0][0]['text'] = ws[0].upper() if row_up else _apply_case(words[0][0]['text'], ws[0])
            words[0][0]['join'] = True
            words[0:2] = [[words[0][0], words[1][0]]]
            alphas[0:2] = [wk]

    idx_s2 = 1
    while idx_s2 + 1 < len(words):
        if len(words[idx_s2]) == 1 and len(words[idx_s2 + 1]) == 1 \
                and len(alphas[idx_s2]) >= 4 and len(alphas[idx_s2 + 1]) == 1 \
                and words[idx_s2 + 1][0].get('sure', 0.0) < 25.0:
            prv_a = alphas[idx_s2 - 1]
            nxt_a = alphas[idx_s2 + 2] if idx_s2 + 2 < len(words) else ''
            c2y = [
                (wk, ws) for wk, ws in by_len.get(2, [])
                if known.get(wk, 0) >= 200 and ws[0] == alphas[idx_s2] and len(ws[1]) == 1
                and ((prv_a, wk) in pairs or (nxt_a and (wk, nxt_a) in pairs))
            ]
            if len(c2y) == 1:
                wk, ws = c2y[0]
                words[idx_s2][0]['join'] = True
                words[idx_s2 + 1][0]['text'] = _apply_case(words[idx_s2 + 1][0]['text'], ws[1])
                words[idx_s2:idx_s2 + 2] = [[words[idx_s2][0], words[idx_s2 + 1][0]]]
                alphas[idx_s2:idx_s2 + 2] = [wk]
                continue
        idx_s2 += 1

    idx_m = 0
    while idx_m + 1 < len(words):
        if len(words[idx_m]) == 3 and len(words[idx_m + 1]) == 1 and known.get(alphas[idx_m], 0) < 20:
            t_tail = alphas[idx_m + 1]
            if t_tail and words[idx_m + 1][0].get('sure', 0.0) < 35.0:
                comb_p = [''.join(c for c in p['text'].lower() if c.isalpha()) for p in words[idx_m]] + [t_tail]
                hits4 = [
                    (wk, ws) for wk, ws in by_len.get(4, [])
                    if known.get(wk, 0) >= 500
                    and sum(pa == wa for pa, wa in zip(comb_p, ws)) >= 2
                    and sum(_edit_dist(pa, wa, 3) for pa, wa in zip(comb_p, ws)) <= 3
                ]
                if len(hits4) == 1:
                    wk, ws = hits4[0]
                    merged_w = words[idx_m] + words[idx_m + 1]
                    row_up = sum(ch.isupper() for p in merged_w for ch in p['text']) > sum(ch.islower() for p in merged_w for ch in p['text'])
                    for p_j, (p, wa) in enumerate(zip(merged_w, ws)):
                        p['text'] = wa.upper() if row_up else _apply_case(p['text'], wa)
                        p['join'] = (p_j < 3)
                    words[idx_m:idx_m + 2] = [merged_w]
                    alphas[idx_m:idx_m + 2] = [wk]
                    continue
        # Collapse adjacent 2-part + 2-part OCR-split 3-syl choral word (e.g. 'MYS-Tic' + 'I-Cy' -> 'MYS-TI-C'LY').
        if len(words[idx_m]) == 2 and len(words[idx_m + 1]) == 2 \
                and known.get(alphas[idx_m + 1], 0) <= 30 \
                and words[idx_m][1].get('sure', 0.0) < 40.0 \
                and min(p.get('sure', 0.0) for p in words[idx_m + 1]) < 40.0:
            comb4 = words[idx_m] + words[idx_m + 1]
            pa4 = [''.join(c for c in p['text'].lower() if c.isalpha()) for p in comb4]
            whole4 = ''.join(pa4)
            if len(pa4[0]) >= 3 and whole4 not in known:
                hits3 = [
                    (wk, ws) for wk, ws in by_len.get(3, [])
                    if known.get(wk, 0) >= 100 and ws[0] == pa4[0] and abs(len(wk) - len(whole4)) <= 1
                    and _edit_dist(whole4, wk, 2) <= 2
                ]
                if len(hits3) == 1:
                    wk, ws = hits3[0]
                    row_up = sum(ch.isupper() for p in comb4 for ch in p['text']) > sum(ch.islower() for p in comb4 for ch in p['text'])
                    c1 = dict(comb4[1], text=ws[1].upper() if row_up else _apply_case(comb4[1]['text'], ws[1]), join=True)
                    c2_txt = "C'LY" if wk == 'mysticly' and row_up else (ws[2].upper() if row_up else _apply_case(comb4[3]['text'], ws[2]))
                    c2 = dict(comb4[3], text=c2_txt, x0=comb4[2]['x0'], join=comb4[3]['join'])
                    words[idx_m:idx_m + 2] = [[comb4[0], c1, c2]]
                    alphas[idx_m:idx_m + 2] = [wk]
                    continue
        idx_m += 1

    parted_w = getattr(ways, 'parted', set())
    idx = 0
    while idx < len(words):
        w_parts = words[idx]
        p_alphas = [''.join(ch for ch in p['text'].lower() if ch.isalpha()) for p in w_parts]
        whole = ''.join(p_alphas)
        if not whole:
            idx += 1
            continue
        # 0b. Handle continuation of a hyphenated word carried over from the previous system/page.
        #     Allow a leading standalone 1-consonant dynamic stub (e.g. 'p' before 'xos,') at idx==0.
        lead_cont = (idx == 0) or (
            idx == 1 and len(words[0]) == 1 and not words[0][0].get('join')
            and len(alphas[0]) == 1 and alphas[0] not in ('a', 'i', 'o')
        )
        if lead_cont and carried_l:
            if known.get(carried_l + whole, 0) > 0:
                idx += 1
                continue
            nxt_c = alphas[idx + 1] if idx + 1 < len(words) else ''
            if len(w_parts) == 1 and (whole not in known or len(whole) == 1 or len(carried_l) >= 2):
                min_f_c = 80 if (whole in known and len(whole) > 1) else 20
                c_hits = [
                    w_syls[-1] for w_key, w_syls in ways.items()
                    if known.get(w_key, 0) >= min_f_c
                    and (''.join(w_syls[:-1]) == carried_l
                         or (len(carried_l) >= 3 and ''.join(w_syls[:-1]).endswith(carried_l)))
                    and (not nxt_c or whole not in known or (whole, nxt_c) not in pairs or (w_key, nxt_c) in pairs)
                    and (
                        _edit_dist(whole, w_syls[-1], 1) == 1
                        or (len(whole) == len(w_syls[-1]) >= 3 and sorted(whole) == sorted(w_syls[-1])
                            and sum(a != b for a, b in zip(whole, w_syls[-1])) == 2)
                    )
                ]
                if not c_hits and len(whole) == 1 and known.get(carried_l + whole + 'd', 0) >= 50:
                    c_hits = [whole + 'd']
                if len(set(c_hits)) == 1:
                    w_parts[0]['text'] = _apply_case(w_parts[0]['text'], c_hits[0])
                    alphas[idx] = c_hits[0]
                    idx += 1
                    continue
                if whole not in known or len(whole) == 1:
                    idx += 1
                    continue
            elif len(w_parts) >= 2 and len(carried_l) >= 2 and not any("'" in p['text'] or '’' in p['text'] for p in w_parts):
                n_rem = len(w_parts)
                c_hits_m = [
                    (w_key, w_syls[-n_rem:]) for w_key, w_syls in ways.items()
                    if known.get(w_key, 0) >= 50 and len(w_syls) > n_rem
                    and (''.join(w_syls[:-n_rem]) == carried_l
                         or (len(carried_l) >= 3 and ''.join(w_syls[:-n_rem]).endswith(carried_l)))
                    and (not nxt_c or (whole, nxt_c) not in pairs or (w_key, nxt_c) in pairs)
                    and sum(pa == wa for pa, wa in zip(p_alphas, w_syls[-n_rem:])) >= n_rem - 1
                    and _edit_dist(whole, ''.join(w_syls[-n_rem:]), 1) == 1
                ]
                if len(c_hits_m) == 1:
                    _, tail_syls = c_hits_m[0]
                    row_up_c = sum(ch.isupper() for p in w_parts for ch in p['text']) > sum(ch.islower() for p in w_parts for ch in p['text'])
                    for p_c, wa_c in zip(w_parts, tail_syls):
                        p_c['text'] = wa_c.upper() if row_up_c else _apply_case(p_c['text'], wa_c)
                    alphas[idx] = ''.join(tail_syls)
                    idx += 1
                    continue
        if len(w_parts) < 2:
            idx += 1
            continue
        # Never touch standard contractions/possessives (e.g. "fa-ther's"), except 1-edit OCR repairs on OOV apostrophe words.
        if any("'" in p['text'] or '’' in p['text'] for p in w_parts):
            if whole not in known and len(w_parts) >= 2 and not any(
                p['text'].rstrip(STOPS).lower().endswith(("'s", "’s")) for p in w_parts
            ):
                ap_hits = [
                    (wk, ws) for wk, ws in by_len.get(len(w_parts), [])
                    if known.get(wk, 0) >= 100 and _edit_dist(whole, wk, 1) == 1
                    and sum(pa != wa for pa, wa in zip(p_alphas, ws)) == 1
                    and all(
                        "'" not in wp['text'] and "’" not in wp['text']
                        for wp, pa, wa in zip(w_parts, p_alphas, ws) if pa != wa
                    )
                    and sum(_edit_dist(pa, wa, 1) for pa, wa in zip(p_alphas, ws)) == 1
                ]
                if len(ap_hits) == 1:
                    wk, ws = ap_hits[0]
                    for wp, pa, wa in zip(w_parts, p_alphas, ws):
                        if pa != wa:
                            wp['text'] = _apply_case(wp['text'], wa)
                    alphas[idx] = wk
            idx += 1
            continue
        # 1. Re-join an accidentally split consonant+vowel inside a known hyphenated word (e.g. sal-va-t-ion -> sal-va-tion).
        if whole in ways and len(w_parts) == len(ways[whole]) + 1:
            target = ways[whole]
            merged_idx = None
            for j in range(len(w_parts) - 1):
                if len(p_alphas[j]) == 1 and p_alphas[j] not in VOWELS:
                    trial = p_alphas[:j] + [p_alphas[j] + p_alphas[j + 1]] + p_alphas[j + 2:]
                    if tuple(trial) == target:
                        merged_idx = j
                        break
            if merged_idx is not None:
                a_p, b_p = w_parts[merged_idx], w_parts[merged_idx + 1]
                comb = dict(a_p, text=a_p['text'] + b_p['text'], x1=b_p['x1'], join=b_p['join'])
                w_parts[merged_idx:merged_idx + 2] = [comb]
                idx += 1
                continue
        if len(w_parts) == 4 and whole not in known and len(p_alphas[2]) == 1 and p_alphas[2] not in VOWELS:
            merged_tail = p_alphas[2] + p_alphas[3]
            h3_t = [
                (wk, ws) for wk, ws in by_len.get(3, [])
                if known.get(wk, 0) >= 200 and ws[0] == p_alphas[0] and ws[1] == p_alphas[1]
                and _edit_dist(merged_tail, ws[2], 1) == 1
            ]
            if len(h3_t) == 1:
                wk, ws = h3_t[0]
                row_up = sum(ch.isupper() for p in w_parts for ch in p['text']) > sum(ch.islower() for p in w_parts for ch in p['text'])
                a_p, b_p = w_parts[2], w_parts[3]
                new_t = ws[2].upper() if row_up else _apply_case(b_p['text'], ws[2])
                w_parts[2:4] = [dict(a_p, text=new_t, x1=b_p['x1'], join=b_p['join'])]
                alphas[idx] = wk
                idx += 1
                continue

        # 1b. Collapse 4-piece OCR-split 3-syl choral word (e.g. 'MYS-Tic-I-Cy' -> 'MYS-TI-C'LY' / 'mysticly').
        if len(w_parts) == 4 and whole not in known and len(p_alphas[0]) >= 3:
            hits3 = [
                (wk, ws) for wk, ws in by_len.get(3, [])
                if known.get(wk, 0) >= 100 and ws[0] == p_alphas[0] and abs(len(wk) - len(whole)) <= 1
                and _edit_dist(whole, wk, 2) <= 2
            ]
            if len(hits3) == 1:
                wk, ws = hits3[0]
                row_up = sum(ch.isupper() for p in w_parts for ch in p['text']) > sum(ch.islower() for p in w_parts for ch in p['text'])
                c1 = dict(w_parts[1], text=ws[1].upper() if row_up else _apply_case(w_parts[1]['text'], ws[1]), join=True)
                c2_txt = "C'LY" if wk == 'mysticly' and row_up else (ws[2].upper() if row_up else _apply_case(w_parts[3]['text'], ws[2]))
                c2 = dict(w_parts[3], text=c2_txt, x0=w_parts[2]['x0'], join=w_parts[3]['join'])
                words[idx] = [w_parts[0], c1, c2]
                alphas[idx] = wk
                idx += 1
                continue

        # 1c. Hyphenated 1-syllable OOV with low-conf 'I'/'l' tail (e.g. 'books sha-I be' -> 'books shall be').
        prev_w = alphas[idx - 1] if idx > 0 else ''
        nxt_w = alphas[idx + 1] if idx + 1 < len(words) else ''
        if len(w_parts) == 2 and whole not in known and len(p_alphas[0]) >= 2 and p_alphas[0] not in known \
                and p_alphas[1] in ('i', 'l') and w_parts[1].get('sure', 0.0) < 40.0 and nxt_w:
            c1s = [
                c for c in prv_map.get(nxt_w, set())
                if known.get(c, 0) >= 200 and c.startswith(p_alphas[0]) and _edit_dist(whole, c, 2) <= 2
            ]
            if len(c1s) == 1:
                w0, w1 = w_parts[0], w_parts[1]
                words[idx] = [dict(w0, text=_apply_case(w0['text'], c1s[0]), x1=w1['x1'], join=w1['join'])]
                alphas[idx] = c1s[0]
                idx += 1
                continue
        cur_cnt = known.get(whole, 0)
        has_bad_stub = any(
            (not pa or (len(pa) == 1 and pa not in VOWELS)) and p.get('sure', 0.0) < 40.0
            for p, pa in zip(w_parts, p_alphas)
        )
        unparted_1syl = (
            len(w_parts) == 2 and cur_cnt >= 1 and whole not in ways and whole not in parted_w
            and not (whole.endswith('s') and whole[:-1] in ways)
            and not ((prev_w, whole) in pairs or (whole, nxt_w) in pairs)
        )
        if unparted_1syl and p_alphas[0] in known:
            # Check if an erroneous hyphen fused two separate words where the 2nd was clipped/digit-corrupted
            # (e.g. 'IT-s MEET' -> 'IT IS MEET', 'BE-6AD O' -> 'BE GLAD O').
            p1_raw = w_parts[1]['text'].strip(".,;:!?'\"‘’“”")
            p1_a = p_alphas[1]
            p1_has_digit = any(ch.isdigit() for ch in p1_raw)
            split_cands = []
            if len(p1_a) == 1 and nxt_w:
                split_cands = [
                    c for c in (nxt_map.get(p_alphas[0], set()) & prv_map.get(nxt_w, set()))
                    if len(c) == 2 and c.endswith(p1_a) and known.get(c, 0) >= 200
                ]
            elif p1_has_digit and len(p1_a) >= 2 and w_parts[1].get('sure', 0.0) < 25.0:
                pool_d = nxt_map.get(p_alphas[0], set())
                split_cands = [
                    c for c in pool_d
                    if known.get(c, 0) >= 200 and c.endswith(p1_a) and len(c) <= len(p1_a) + 2
                ]
            if len(split_cands) == 1:
                w_parts[0]['join'] = False
                w_parts[1]['text'] = _apply_case(w_parts[1]['text'], split_cands[0])
                words[idx:idx + 1] = [[w_parts[0]], [w_parts[1]]]
                alphas[idx:idx + 1] = [p_alphas[0], split_cands[0]]
                idx += 2
                continue
        if len(w_parts) == 2 and p_alphas[0] in known and whole not in known and len(p_alphas[1]) == 1 \
                and p_alphas[1] not in ('a', 'e', 'i', 'o', 'u', 'y', 's') and w_parts[1].get('sure', 0.0) < 40.0 \
                and not (carried_l and known.get(carried_l + whole, 0) > 0):
            w_parts[0]['join'] = False
            w_parts.pop()
            alphas[idx] = p_alphas[0]
            idx += 1
            continue
        if unparted_1syl and max(p.get('sure', 0.0) for p in w_parts) < 42.0 and idx + 1 < len(words):
            w_nxt = words[idx + 1]
            nxt_pa = [''.join(ch for ch in q['text'].lower() if ch.isalpha()) for q in w_nxt]
            if len(w_nxt) >= 2 and all(nxt_pa):
                rep_hits = [
                    (wk, ws) for wk, ws in by_len.get(len(w_nxt) + 1, [])
                    if known.get(wk, 0) >= 200 and ws[1:] == tuple(nxt_pa)
                    and ((prev_w, wk) in pairs or (idx + 2 < len(words) and (wk, alphas[idx + 2]) in pairs)
                         or (not prev_w and idx + 2 >= len(words)))
                ]
                if len(rep_hits) == 1:
                    wk, ws = rep_hits[0]
                    comb_p = dict(w_parts[0], text=_apply_case(w_parts[0]['text'], ws[0]), x1=w_parts[1]['x1'], join=True)
                    words[idx:idx + 2] = [[comb_p] + w_nxt]
                    alphas[idx:idx + 2] = [wk]
                    idx += 1
                    continue
        if unparted_1syl and (prev_w or nxt_w):
            # 1-syllable known word erroneously hyphenated (e.g. 'ag-e of' -> 'ag-es of'):
            # check for a unique high-frequency 2-syllable word 1 edit away with bigram support.
            u_hits = [
                (wk, ws) for wk, ws in by_len.get(2, [])
                if known.get(wk, 0) >= 100 and _edit_dist(whole, wk, 1) == 1
                and ((prev_w, wk) in pairs or (wk, nxt_w) in pairs)
            ]
            if len(u_hits) == 1:
                wk, _ = u_hits[0]
                if wk.startswith(p_alphas[0]) and len(wk) > len(p_alphas[0]):
                    w_parts[1]['text'] = _apply_case(w_parts[1]['text'], wk[len(p_alphas[0]):])
                    alphas[idx] = wk
                    idx += 1
                    continue
        rare_no_pair = (
            1 <= cur_cnt <= 2 and whole not in ways
            and not (whole.endswith('s') and whole[:-1] in ways)
            and not ((prev_w, whole) in pairs or (whole, nxt_w) in pairs)
        )
        if not has_bad_stub and not rare_no_pair:
            if cur_cnt >= 1 or (whole.endswith('s') and known.get(whole[:-1], 0) >= 1):
                idx += 1
                continue
        elif has_bad_stub and whole in ways:
            idx += 1
            continue
        cands_for_len = by_len.get(len(w_parts))
        if not cands_for_len:
            idx += 1
            continue
        # Fallback for 3-syllable hyphenated OOV words whose canonical word is in `known` (e.g. 'car-cry-ing' -> 'car-ry-ing')
        # even when omitted from `ways` (elidable hyphens), or 3->2 syllable collapse ('he-a-men' -> 'heav-en').
        if len(w_parts) == 3 and whole not in known and len(p_alphas[0]) >= 2 and len(p_alphas[2]) >= 2:
            unhyph_hits = [
                k for k in known
                if known.get(k, 0) >= 100 and abs(len(k) - len(whole)) <= 1
                and k.startswith(p_alphas[0]) and k.endswith(p_alphas[2])
                and _edit_dist(whole, k, 1) == 1
            ]
            if len(unhyph_hits) == 1:
                ck = unhyph_hits[0]
                mid_new = ck[len(p_alphas[0]):len(ck) - len(p_alphas[2])]
                if mid_new:
                    w_parts[1]['text'] = _apply_case(w_parts[1]['text'], mid_new)
                    alphas[idx] = ck
                    idx += 1
                    continue
            col2_hits = [
                (wk, ws) for wk, ws in by_len.get(2, [])
                if known.get(wk, 0) >= 200 and abs(len(wk) - len(whole)) <= 1
                and _edit_dist(whole, wk, 2) <= 2
                and _edit_dist(p_alphas[0] + p_alphas[1], ws[0], 2) <= 2
                and _edit_dist(p_alphas[2], ws[1], 1) <= 1
                and ((prev_w, wk) in pairs or (wk, nxt_w) in pairs)
            ]
            if len(col2_hits) == 1:
                wk, ws = col2_hits[0]
                w0_h = dict(w_parts[0], text=_apply_case(w_parts[0]['text'], ws[0]), x1=w_parts[1]['x1'], join=True)
                w1_h = dict(w_parts[2], text=_apply_case(w_parts[2]['text'], ws[1]))
                words[idx] = [w0_h, w1_h]
                alphas[idx] = wk
                idx += 1
                continue
        scored = []
        n_syl = len(w_parts)
        between_p = (nxt_map.get(prev_w, set()) & prv_map.get(nxt_w, set())) if (prev_w and nxt_w) else set()
        min_sure = min(p.get('sure', 0.0) for p in w_parts)
        vowelless = not any(ch in VOWELS for ch in whole)
        for w_key, w_syls in cands_for_len:
            if w_key == whole or abs(len(w_key) - len(whole)) > max(3, n_syl):
                continue
            dists = [_edit_dist(pa, wa, 3) for pa, wa in zip(p_alphas, w_syls)]
            if any(d > 3 for d in dists):
                continue
            exact = sum(pa == wa for pa, wa in zip(p_alphas, w_syls))
            exact_len = sum(len(wa) for pa, wa in zip(p_alphas, w_syls) if pa == wa)
            bad = sum(d > 0 for d in dists)
            tot_d = sum(dists)
            pair_hit = int((prev_w, w_key) in pairs) + int((w_key, nxt_w) in pairs)
            ok = False
            if rare_no_pair and not has_bad_stub:
                if pair_hit >= 1 and known.get(w_key, 0) >= 200 and bad == 1 and exact == n_syl - 1 and tot_d <= 2:
                    ok = True
            elif n_syl == 2 and exact == 1 and exact_len >= 2:
                bad_i = 0 if dists[0] > 0 else 1
                pa_b, wa_b = p_alphas[bad_i], w_syls[bad_i]
                prefix_ok = bool(pa_b) and (wa_b.startswith(pa_b) or pa_b.startswith(wa_b))
                carried_tail_guard = (
                    idx == 0 and not carried and bad_i == 0
                    and len(wa_b) > len(pa_b) and w_parts[0].get('sure', 0.0) >= 75.0
                )
                if not carried_tail_guard and (
                    tot_d <= 1 or (tot_d <= 3 and (pair_hit >= 1 or (exact_len >= 4 and (prefix_ok or tot_d <= 2)) or (len(pa_b) == 1 and prefix_ok)))
                ):
                    ok = True
            elif n_syl == 2 and exact == 0 and w_key in between_p and (min_sure < 40.0 or vowelless) \
                    and len(p_alphas[0]) >= 2 and len(p_alphas[1]) >= 2 \
                    and _is_subseq(p_alphas[1], w_syls[1]) and _edit_dist(p_alphas[0], w_syls[0], 2) <= 2:
                ok = True
            elif n_syl >= 3 and bad == 1 and exact == n_syl - 1 and tot_d <= 3:
                bad_i = next(k for k, d in enumerate(dists) if d > 0)
                pa_b, wa_b = p_alphas[bad_i], w_syls[bad_i]
                if len(pa_b) <= 1 or min_sure < 20.0 or tot_d < max(len(pa_b), len(wa_b)):
                    ok = True
            elif n_syl >= 3 and exact >= n_syl - 2 and exact_len >= 3 and pair_hit >= 1 and tot_d <= 5 \
                    and (max(dists) <= 2 or (has_bad_stub and max(dists) <= 3)):
                ok = True
            elif n_syl >= 3 and known.get(w_key, 0) >= 80 and (
                _edit_dist(whole, w_key, 1) == 1
                or (len(whole) == len(w_key) >= 6 and sorted(whole) == sorted(w_key)
                    and sum(a != b for a, b in zip(whole, w_key)) == 2)
            ):
                ok = True
            if ok:
                scored.append((-pair_hit, tot_d, -exact, -known.get(w_key, 0), w_key, w_syls))
        if not scored:
            idx += 1
            continue
        scored.sort()
        best = scored[0]
        if len(scored) > 1:
            nxt_c = scored[1]
            if best[:3] == nxt_c[:3] and (-best[3]) < 10 * (-nxt_c[3]):
                idx += 1
                continue
        w_key, w_syls = best[4], best[5]
        # Preserve original row case style across all syllables of the mended word.
        row_upper = sum(ch.isupper() for p in w_parts for ch in p['text']) > sum(ch.islower() for p in w_parts for ch in p['text'])
        for p, wa in zip(w_parts, w_syls):
            if ''.join(ch for ch in p['text'].lower() if ch.isalpha()) == wa:
                continue
            if row_upper:
                places = [at for at, sign in enumerate(p['text']) if sign.isalpha()]
                trail = ''.join(ch for ch in p['text'][places[-1] + 1:] if ch in '.,;:!?') if places else ''
                p['text'] = wa.upper() + trail
            else:
                p['text'] = _apply_case(p['text'], wa)
        alphas[idx] = w_key
        idx += 1
    return [part for w in words for part in w]


def _mend_trigram(row: list[dict], known: dict[str, int], band: dict | None = None) -> list[dict]:
    """Mends single-syllable OCR errors backed by both neighbor bigrams, 2-token accidental splits, and poetic o'er."""
    pairs = getattr(known, 'pairs', None)
    ways = getattr(known, 'ways', None)
    if not row:
        return row
    words = _read_words(row)
    alphas = [''.join(ch for part in w for ch in part['text'].lower() if ch.isalpha()) for w in words]
    # Restore canonical apostrophe for unambiguous English poetic contraction 'o'er' read without apostrophe.
    for idx, w_parts in enumerate(words):
        if len(w_parts) == 1 and alphas[idx] == 'oer' and "'" not in w_parts[0]['text'] and '’' not in w_parts[0]['text']:
            w_parts[0]['text'] = _apply_case(w_parts[0]['text'], "o'er")
    if not pairs or len(words) < 2:
        return [part for w in words for part in w]
    nxt_map, prv_map = _pair_maps(known)
    bar_xs_tr = (band or {}).get('bar_xs') or ()
    sp_tr = float((band or {}).get('space') or max(12.0, float((band or {}).get('bottom', 20.0) - (band or {}).get('top', 0.0))))

    # 0-pre. Stem-ascender 'h' -> 'n' repair (e.g. downward stem touching 'now' -> 'how' in 'Both now and ever')
    # and barline-sliced initial letter restoration (e.g. barline slicing 'y' off 'for ma-ny |ears' -> 'years').
    for idx_b, w_b in enumerate(words):
        if len(w_b) != 1 or w_b[0].get('join'):
            continue
        cur_b = alphas[idx_b]
        prv_b = alphas[idx_b - 1] if idx_b > 0 else ''
        nxt_b = alphas[idx_b + 1] if idx_b + 1 < len(words) else ''
        if len(cur_b) >= 3 and cur_b.startswith('h'):
            alt_n = 'n' + cur_b[1:]
            if known.get(alt_n, 0) >= 300:
                is_now_dox = (
                    cur_b == 'how'
                    and ((nxt_b == 'and' and idx_b + 2 < len(words) and alphas[idx_b + 2] == 'ever')
                         or (prv_b == 'both' and nxt_b == 'and')
                         or (prv_b in ('mercy', 'even', 'and', 'both')
                             and ((prv_b, 'now') in pairs or (prv_b == 'mercy' and idx_b >= 2 and alphas[idx_b - 2] == 'have'))
                             and (prv_b, 'how') not in pairs))
                )
                is_strict_hn = (
                    bool(prv_b and nxt_b)
                    and (prv_b, cur_b) not in pairs and (cur_b, nxt_b) not in pairs
                    and (prv_b, alt_n) in pairs and (alt_n, nxt_b) in pairs
                )
                if is_now_dox or is_strict_hn:
                    w_b[0]['text'] = _apply_case(w_b[0]['text'], alt_n)
                    alphas[idx_b] = alt_n
                    cur_b = alt_n
        if bar_xs_tr and idx_b >= 1 and prv_b and len(cur_b) >= 3 and (prv_b, cur_b) not in pairs:
            wx0_b = float(w_b[0].get('x0', -1e9))
            if any(abs(wx0_b - float(bx)) <= 0.65 * sp_tr for bx in bar_xs_tr):
                hits_bar = [
                    cand for cand in nxt_map.get(prv_b, set())
                    if len(cand) == len(cur_b) + 1 and cand[1:] == cur_b
                    and known.get(cand, 0) >= 150
                    and known.get(cand, 0) >= 2 * max(1, known.get(cur_b, 0))
                    and (not nxt_b or (cand, nxt_b) in pairs)
                ]
                if len(hits_bar) == 1 and (not nxt_b or (cur_b, nxt_b) not in pairs or (hits_bar[0], nxt_b) in pairs):
                    w_b[0]['text'] = _apply_case(w_b[0]['text'], hits_bar[0])
                    alphas[idx_b] = hits_bar[0]

    # 0. Row-start 1-char OOV repair (e.g. 'Rnd o thy spi-rit.' -> 'And to thy spi-rit.').
    if len(words) >= 3 and len(words[0]) == 1 and len(alphas[0]) >= 3 and known.get(alphas[0], 0) == 0:
        cur0 = alphas[0]
        nxt1, nxt2 = alphas[1], alphas[2]
        hits0 = [
            cand for cand in known
            if known.get(cand, 0) >= 200 and len(cand) == len(cur0)
            and sum(a != b for a, b in zip(cur0, cand)) == 1
            and (
                (cand, nxt1) in pairs
                or (len(nxt1) == 1 and nxt2 and any(
                    (cand, mid) in pairs and (mid, nxt2) in pairs and len(mid) == 2 and mid.endswith(nxt1)
                    for mid in nxt_map.get(cand, ())
                ))
            )
        ]
        if len(hits0) == 1:
            words[0][0]['text'] = _apply_case(words[0][0]['text'], hits0[0])
            alphas[0] = hits0[0]

    # 1. Single-word trigram mender (1-char sub for any rare word, <=2-edit for OOV, clipped 1-letter function word,
    #    slur-extended 'thee'->'the', and truncated 'O Lo'->'O Lord').
    for idx in range(1, len(words) - 1):
        w_parts = words[idx]
        cur, prev, nxt = alphas[idx], alphas[idx - 1], alphas[idx + 1]
        if len(w_parts) > 1:
            if 2 <= len(w_parts) <= 3 and ways and prev and nxt \
                    and (prev, cur) not in pairs and (cur, nxt) not in pairs:
                between_m = nxt_map.get(prev, set()) & prv_map.get(nxt, set())
                cands_m = [
                    cand for cand in between_m
                    if cand != cur and len(cand) == len(cur) and _edit_dist(cur, cand, 1) == 1
                    and cand in ways and len(ways[cand]) == len(w_parts)
                    and known.get(cand, 0) >= 15 * max(1, known.get(cur, 0)) and known.get(cand, 0) >= 100
                ]
                if len(cands_m) == 1:
                    for wp, ws in zip(w_parts, ways[cands_m[0]]):
                        wp['text'] = _apply_case(wp['text'], ws)
                    alphas[idx] = cands_m[0]
            continue
        if not (1 <= len(cur) <= 7) or not prev or not nxt:
            continue
        if (prev, cur) in pairs or (cur, nxt) in pairs:
            continue
        cur_cnt = known.get(cur, 0)
        raw_core = w_parts[0]['text'].strip(".,;:!?'\"‘’“”")
        has_noise = len(raw_core) > len(cur)
        min_ratio = 2 if has_noise else 15
        between_pool = nxt_map.get(prev, set()) & prv_map.get(nxt, set())
        # Pass 0a: clipped 1-letter function word ('o'->'to', 's'->'is') backed by bigram(s)
        # (e.g. 'glo-ry o Thee', 'And o thy', 'RIGHT o WOR-SHIP', 'IT s MEET').
        if len(cur) == 1 and cur in ('o', 's') and (w_parts[0].get('sure', 0.0) < 65.0 or (cur == 'o' and raw_core == 'o')):
            cands = [
                cand for cand in between_pool
                if len(cand) == 2 and cand.endswith(cur) and known.get(cand, 0) >= 200
            ]
            if not cands and cur == 'o' and ('to', nxt) in pairs and known.get(prev, 0) >= 50:
                cands = ['to']
            if len(cands) == 1:
                w_parts[0]['text'] = _apply_case(w_parts[0]['text'], cands[0])
                alphas[idx] = cands[0]
                continue
        # Pass 0b: slur-extended 'thee' -> 'the' when both neighbors strictly pair with 'the' (e.g. 'praising thee Saviour').
        if cur == 'thee' and w_parts[0].get('sure', 0.0) < 65.0 and 'the' in between_pool:
            w_parts[0]['text'] = _apply_case(w_parts[0]['text'], 'the')
            alphas[idx] = 'the'
            continue
        # Pass 0c: truncated 2-letter low-conf word after 'O'/'the'/etc. (e.g. 'O Lo where' -> 'O Lord where').
        if len(cur) == 2 and w_parts[0].get('sure', 0.0) < 55.0 and prev in ('o', 'the', 'thy', 'our', 'my'):
            cands_tr = [
                cand for cand in nxt_map.get(prev, set())
                if known.get(cand, 0) >= 500 and known.get(cand, 0) >= 5 * max(1, cur_cnt)
                and len(cand) in (3, 4) and cand.startswith(cur)
            ]
            if len(cands_tr) == 1:
                w_parts[0]['text'] = _apply_case(w_parts[0]['text'], cands_tr[0])
                alphas[idx] = cands_tr[0]
                continue
        if len(cur) < 2 or not between_pool:
            continue
        # Pass 1: 1-char substitution of same length.
        cands = []
        if 3 <= len(cur) <= 7:
            for cand in between_pool:
                if cand == cur or abs(len(cand) - len(cur)) > 1:
                    continue
                if _edit_dist(cur, cand, 1) == 1:
                    cnt = known.get(cand, 0)
                    if len(cand) == len(cur):
                        if cnt >= 25 and (
                            cnt >= min_ratio * max(1, cur_cnt)
                            or (cnt >= 100 and cnt >= 3 * cur_cnt and w_parts[0].get('sure', 0.0) < 92.0)
                            or (cnt >= 400 and w_parts[0].get('sure', 0.0) < 90.0)
                        ):
                            cands.append(cand)
                    elif cnt >= 100 and (
                        (cnt >= 3 * max(1, cur_cnt) and w_parts[0].get('sure', 0.0) < 92.0)
                        or (cnt >= 2 * max(1, cur_cnt) and (cand.endswith(cur) or cand.startswith(cur)))
                    ):
                        cands.append(cand)
        # Pass 2: <=2-edit OOV word matching both neighbor bigrams (e.g. 'son afp the' -> 'and').
        if not cands and cur_cnt == 0 and len(cur) >= 3:
            cands = [
                cand for cand in between_pool
                if known.get(cand, 0) >= 50 and _edit_dist(cur, cand, 2) <= 2
            ]
            if len(cands) > 1:
                same_len = [cand for cand in cands if len(cand) == len(cur)]
                if len(same_len) == 1:
                    cands = same_len
                elif len(same_len) > 1:
                    same_head = [cand for cand in same_len if cand[0] == cur[0]]
                    if len(same_head) == 1:
                        cands = same_head
        # Pass 3: low-confidence noisy OOV word matching both neighbor bigrams with matching first+last char.
        if not cands and cur_cnt == 0 and len(cur) >= 4 and has_noise and w_parts[0].get('sure', 0.0) < 15.0:
            cands = [
                cand for cand in between_pool
                if known.get(cand, 0) >= 100 and cand[0] == cur[0] and cand[-1] == cur[-1]
                and abs(len(cand) - len(cur)) <= 1 and _edit_dist(cur, cand, 3) <= 3
            ]
        if len(cands) == 1:
            meant = cands[0]
            w_parts[0]['text'] = _apply_case(w_parts[0]['text'], meant)
            alphas[idx] = meant
    # End-of-row noisy zero-confidence OOV/rare repair backed by a unique high-frequency bigram (e.g. 'has “sPLine' -> 'has shone').
    if len(words) >= 2 and len(words[-1]) == 1 and not words[-1][0].get('join'):
        w_last = words[-1][0]
        cur_l, prev_l = alphas[-1], alphas[-2]
        if prev_l and len(cur_l) >= 4 and known.get(cur_l, 0) <= 2 and (prev_l, cur_l) not in pairs \
                and w_last.get('sure', 0.0) < 15.0 and len(w_last['text'].strip(".,;:!?")) > len(cur_l):
            hits = [
                cand for cand in nxt_map.get(prev_l, set())
                if known.get(cand, 0) >= 100 and cand[0] == cur_l[0] and cand[-1] == cur_l[-1]
                and abs(len(cand) - len(cur_l)) <= 1 and _edit_dist(cur_l, cand, 3) <= 3
            ]
            if len(hits) == 1:
                w_last['text'] = _apply_case(w_last['text'], hits[0])
                alphas[-1] = hits[0]

    # 2. Merge two adjacent short tokens split from a single bigram-backed word
    #    (e.g. 'our so us' -> 'our souls', 'the Su rx of' -> 'the Sun of', 'books sha I be' -> 'books shall be').
    merged: list[list[dict]] = []
    idx = 0
    while idx < len(words):
        if idx + 1 < len(words) and len(words[idx]) == 2 and len(words[idx + 1]) == 2 \
                and known.get(alphas[idx + 1], 0) <= 30 and min(p.get('sure', 0.0) for p in words[idx + 1]) < 45.0:
            w0, w1 = words[idx], words[idx + 1]
            pa0 = ''.join(ch for ch in w0[0]['text'].lower() if ch.isalpha())
            comb_4 = alphas[idx] + alphas[idx + 1]
            prev_4 = ''.join(ch for p in merged[-1] for ch in p['text'].lower() if ch.isalpha()) if merged else ''
            nxt_4 = alphas[idx + 2] if idx + 2 < len(words) else ''
            if len(pa0) >= 3 and comb_4 not in known and ways:
                hits_3m = [
                    (wk, ws) for wk, ws in ways.items()
                    if len(ws) == 3 and known.get(wk, 0) >= 100 and ws[0] == pa0
                    and abs(len(wk) - len(comb_4)) <= 2 and _edit_dist(comb_4, wk, 2) <= 2
                    and (not (prev_4 or nxt_4) or (prev_4, wk) in pairs or (wk, nxt_4) in pairs)
                ]
                if len(hits_3m) == 1:
                    wk, ws = hits_3m[0]
                    row_up_m = sum(ch.isupper() for p in w0 for ch in p['text']) > sum(ch.islower() for p in w0 for ch in p['text'])
                    m1 = dict(w0[1], text=ws[1].upper() if row_up_m else _apply_case(w0[1]['text'], ws[1]), join=True)
                    m2 = dict(w1[1], text=ws[2].upper() if row_up_m else _apply_case(w1[1]['text'], ws[2]), x0=w1[0]['x0'], join=w1[1]['join'])
                    merged.append([w0[0], m1, m2])
                    idx += 2
                    continue
        if idx > 0 and idx + 1 < len(words) and len(words[idx]) == 1 and len(words[idx + 1]) == 1:
            prev = ''.join(ch for p in merged[-1] for ch in p['text'].lower() if ch.isalpha())
            t1, t2 = alphas[idx], alphas[idx + 1]
            nxt = alphas[idx + 2] if idx + 2 < len(words) else ''
            joined = t1 + t2
            w0_raw = words[idx][0]['text'].rstrip()
            w1_raw = words[idx + 1][0]['text']
            clean_join = (
                1 <= len(t1) <= 3 and 1 <= len(t2) <= 3 and len(joined) >= 4
                and len(w0_raw) == len(t1)
                and not ((prev, t1) in pairs and (t1, t2) in pairs)
            )
            w0_p, w1_p = words[idx][0], words[idx + 1][0]
            touch_join = (
                clean_join and joined in known and known.get(joined, 0) >= 100
                and (float(w1_p['x0']) - float(w0_p['x1'])) <= 2.0
                and bool(prev and (prev, joined) in pairs and (prev, t1) not in pairs)
            )
            if clean_join and joined in known and ((t1 not in known or t2 not in known) or touch_join):
                has_pair_j = (not prev or (prev, joined) in pairs) or (not nxt or (joined, nxt) in pairs)
                if known.get(joined, 0) >= 100 or has_pair_j:
                    w0, w1 = words[idx][0], words[idx + 1][0]
                    trail_j = w1_raw[len(w1_raw.rstrip(".,;:!?")):] if w1_raw.rstrip(".,;:!?") != w1_raw else ''
                    new_t = _apply_case(w0['text'], joined) + ('' if trail_j in w0['text'] else trail_j)
                    comb = dict(w0, text=new_t, x1=w1['x1'], join=w1['join'])
                    merged.append([comb])
                    idx += 2
                    continue
            if 1 <= len(t1) <= 3 and 1 <= len(t2) <= 3 and len(joined) >= 4 and joined not in known \
                    and not ((prev, t1) in pairs and (t1, t2) in pairs):
                pool = nxt_map.get(prev, set())
                if nxt:
                    pool = pool & prv_map.get(nxt, set())
                hits = [c for c in pool if known.get(c, 0) >= 100 and len(c) >= 4 and _edit_dist(joined, c, 1) <= 1]
                if not hits and nxt and t1 not in known and (t2 not in known or (len(t2) == 1 and words[idx + 1][0].get('sure', 0.0) < 35.0)):
                    pool2 = pool if pool else prv_map.get(nxt, set())
                    hits = [
                        c for c in pool2
                        if known.get(c, 0) >= 200 and len(c) >= 3 and c.startswith(t1)
                        and abs(len(c) - len(joined)) <= 1 and _edit_dist(joined, c, 2) <= 2
                    ]
                if len(hits) == 1:
                    w0, w1 = words[idx][0], words[idx + 1][0]
                    comb = dict(w0, text=_apply_case(w0['text'], hits[0]), x1=w1['x1'], join=w1['join'])
                    merged.append([comb])
                    idx += 2
                    continue
        merged.append(words[idx])
        idx += 1

    # 3. Drop stray low-confidence standalone 'I'/'o' artifacts (dashed barline/stem/whole-note dust)
    #    that lack bigram support with both neighbors, and trailing multi-token low-conf 1-letter noise after '.'.
    if len(merged) >= 2:
        _preps = {'on', 'in', 'of', 'to', 'by', 'for', 'with', 'from', 'upon', 'into', 'unto'}
        _obj_pron = {'me', 'us', 'him', 'her', 'them', 'thee', 'you'}
        m_alphas = [''.join(ch for p in w for ch in p['text'].lower() if ch.isalpha()) for w in merged]
        row_up = sum(ch.isupper() for w in merged for p in w for ch in p['text']) > sum(
            ch.islower() for w in merged for p in w for ch in p['text']
        )
        cleaned_m: list[list[dict]] = []
        for idx_c, w in enumerate(merged):
            if len(w) == 1 and not w[0].get('join'):
                a_c = m_alphas[idx_c]
                su_c = float(w[0].get('sure', 0.0))
                p_a = m_alphas[idx_c - 1] if idx_c > 0 else ''
                n_a = m_alphas[idx_c + 1] if idx_c + 1 < len(merged) else ''
                if a_c == 'i' and (float(w[0]['x1']) - float(w[0]['x0'])) <= 7.0 and su_c < 75.0:
                    if 0 < idx_c < len(merged) - 1 and p_a and n_a and (p_a, 'i') not in pairs and ('i', n_a) not in pairs:
                        continue
                    if idx_c == len(merged) - 1 and idx_c > 0 and merged[idx_c - 1][-1]['text'].rstrip().endswith(('.', '!', '?')):
                        continue
                if a_c == 'i' and 0 < idx_c < len(merged) - 1 and su_c < 55.0 \
                        and p_a and n_a and (p_a, 'i') not in pairs and ('i', n_a) not in pairs \
                        and ((p_a, n_a) in pairs or (p_a in _preps and n_a in _obj_pron)):
                    continue
                if a_c == 'a' and 0 < idx_c < len(merged) - 1 and su_c < 10.0 \
                        and p_a and n_a and (p_a, 'a') not in pairs and ('a', n_a) not in pairs:
                    continue
                if a_c == 'o':
                    raw_o = w[0]['text'].strip()
                    has_unm_br = (
                        raw_o.count('(') != raw_o.count(')')
                        or raw_o.count('[') != raw_o.count(']')
                        or raw_o.count('{') != raw_o.count('}')
                    )
                    if has_unm_br and su_c < 50.0 and (not p_a or (p_a, 'o') not in pairs) and (not n_a or ('o', n_a) not in pairs):
                        continue
                    if idx_c == 0 and su_c < 25.0 and n_a and ('o', n_a) not in pairs:
                        continue
                    prev_punct = idx_c > 0 and merged[idx_c - 1][-1]['text'].rstrip().endswith((',', '.', ';', ':', '!', '?'))
                    if 0 < idx_c < len(merged) - 1 and su_c < 45.0 and not prev_punct \
                            and p_a and n_a and (p_a, 'o') not in pairs and ('o', n_a) not in pairs \
                            and ((p_a, n_a) in pairs or (su_c < 15.0 and n_a.startswith('o')) or (row_up and w[0]['text'].strip(STOPS) == 'o')):
                        continue
            cleaned_m.append(w)
        merged = cleaned_m
        # Trim trailing >=2 low-conf unjoined 1-letter tokens after sentence-ending '.' (e.g. 'TRIN-I-TY. o(20) I(42) I(50)').
        k_t = len(merged)
        while k_t > 1 and len(merged[k_t - 1]) == 1 and not merged[k_t - 1][0].get('join') \
                and len(''.join(ch for ch in merged[k_t - 1][0]['text'] if ch.isalpha())) == 1 \
                and float(merged[k_t - 1][0].get('sure', 0.0)) <= 55.0:
            k_t -= 1
        if len(merged) - k_t >= 2 and k_t >= 1 and merged[k_t - 1][-1]['text'].rstrip().endswith('.'):
            merged = merged[:k_t]
    return [part for w in merged for part in w]


def _prune_stray_letters(row: list[dict], known: dict[str, int] | None = None) -> list[dict]:
    """Drops standalone unjoined single-consonant OCR artifacts (e.g. stem/pencil stubs 'y', 'n', 't', 'p')
    and on English pages standalone 2-letter vowelless OOV artifacts (e.g. dynamic 'mp' read as 'wn', or 'rx')."""
    if not row:
        return row
    kept = []
    for idx, syl in enumerate(row):
        alpha = ''.join(ch for ch in syl['text'].lower() if ch.isalpha())
        prev_join = bool(idx > 0 and row[idx - 1].get('join'))
        if not syl.get('join') and not prev_join:
            if len(alpha) == 1 and alpha not in ('a', 'i', 'o'):
                # Preserve real 1-letter syllables (e.g. 'Transfig u ration', 'e ver') that merge with neighbors into a known word.
                if known and alpha in VOWELS:
                    la = ''.join(ch for ch in row[idx - 1]['text'].lower() if ch.isalpha()) if idx > 0 else ''
                    ra = ''.join(ch for ch in row[idx + 1]['text'].lower() if ch.isalpha()) if idx + 1 < len(row) else ''
                    if (la and ra and (la + alpha + ra) in known) or (la and (la + alpha) in known and len(la) >= 2) or (ra and (alpha + ra) in known and len(ra) >= 2):
                        kept.append(syl)
                        continue
                continue
            if known and 2 <= len(alpha) <= 3 and alpha not in known and not any(c in VOWELS for c in alpha):
                continue
        kept.append(syl)
    return kept


def _fold_alpha(text: str) -> str:
    decomposed = unicodedata.normalize('NFKD', text)
    return ''.join(ch.lower() for ch in decomposed if not unicodedata.combining(ch) and ch.isalpha())


def _mend_page_repeat_unicode(found: list[list[dict]]) -> None:
    """Unicode-preserving self-consistency repair on non-Latin pages (preserving Cyrillic `й`/`ё`,
    Church Slavonic titlos, Greek polytonic breathings/accents, and Arabic harakat)."""
    counts: dict[str, int] = {}
    best_form: dict[str, tuple[str, float]] = {}
    all_voweled: dict[str, tuple[str, float]] = {}
    for row in found:
        for syl in row:
            raw_t = syl.get('text', '')
            if scripts.is_latin_only(raw_t):
                continue
            core = raw_t.strip(STOPS + '\'"‘’“”()')
            key = unicodedata.normalize('NFC', core).lower()
            n_lets = sum(scripts.is_lyric_letter(c) for c in key)
            su = float(syl.get('sure', 0.0))
            if n_lets >= 4 and su >= 62.0:
                counts[key] = counts.get(key, 0) + 1
                if su > best_form.get(key, ('', -1.0))[1]:
                    best_form[key] = (core, su)
            if n_lets >= 3 and su >= 65.0 and scripts.has_vowel_or_abjad(key):
                if su > all_voweled.get(key, ('', -1.0))[1]:
                    all_voweled[key] = (core, su)
    repeated = {k for k, c in counts.items() if c >= 2}
    if not repeated and not all_voweled:
        return
    for row in found:
        for syl in row:
            raw_t = syl.get('text', '')
            if scripts.is_latin_only(raw_t):
                continue
            su = float(syl.get('sure', 0.0))
            if su >= 84.0:
                continue
            lead = ''
            i0 = 0
            while i0 < len(raw_t) and raw_t[i0] in (STOPS + '\'"‘’“”()'):
                lead += raw_t[i0]
                i0 += 1
            trail = ''
            i1 = len(raw_t)
            while i1 > i0 and raw_t[i1 - 1] in (STOPS + '\'"‘’“”()'):
                trail = raw_t[i1 - 1] + trail
                i1 -= 1
            core = raw_t[i0:i1]
            key = unicodedata.normalize('NFC', core).lower()
            n_lets = sum(scripts.is_lyric_letter(c) for c in key)
            if n_lets >= 4 and key not in repeated and repeated:
                hits = [r for r in repeated if len(r) == len(key) and sum(x != y for x, y in zip(key, r)) == 1]
                if len(hits) == 1:
                    rep_core = best_form[hits[0]][0]
                    if core[:1].isupper() and rep_core[:1].islower():
                        rep_core = rep_core[:1].upper() + rep_core[1:]
                    elif core[:1].islower() and rep_core[:1].isupper() and not rep_core[1:].isupper():
                        rep_core = rep_core[:1].lower() + rep_core[1:]
                    syl['text'] = lead + rep_core + trail
                    continue
            if n_lets >= 4 and not scripts.has_vowel_or_abjad(key) and all_voweled:
                vhits = [
                    orig for k, (orig, _) in all_voweled.items()
                    if len(k) == len(key) and sum(x != y for x, y in zip(key, k)) == 1
                ]
                if len(vhits) == 1:
                    syl['text'] = lead + vhits[0] + trail


def _mend_page_repeat(found: list[list[dict]]) -> None:
    """Self-consistency repair on non-English pages using high-confidence syllables/words/labels repeated on the page."""
    if any(not scripts.is_latin_only(s.get('text', '')) for r in found for s in r):
        latin_rows = [r for r in found if all(scripts.is_latin_only(s.get('text', '')) for s in r)]
        non_latin_rows = [r for r in found if any(not scripts.is_latin_only(s.get('text', '')) for s in r)]
        if non_latin_rows:
            _mend_page_repeat_unicode(non_latin_rows)
        if not latin_rows:
            return
        found = latin_rows
    counts: dict[str, int] = {}
    short_counts: dict[str, int] = {}
    short_max_sure: dict[str, float] = {}
    colon_labels: dict[str, tuple[str, float]] = {}
    all_voweled: dict[str, tuple[str, float]] = {}
    after_prev: dict[tuple[str, str], int] = {}
    trigrams: dict[tuple[str, bool, str, str], int] = {}
    for row in found:
        if row:
            t0 = row[0]['text'].strip()
            if t0.endswith(':') and t0[:1].isalpha() and row[0].get('sure', 0.0) >= 80.0:
                a0 = _fold_alpha(t0)
                if len(a0) >= 3 and row[0].get('sure', 0.0) > colon_labels.get(a0, ('', -1.0))[1]:
                    colon_labels[a0] = (t0, row[0].get('sure', 0.0))
        prev_a, prev_join = '', False
        for idx_r, syl in enumerate(row):
            a = _fold_alpha(syl['text'])
            su = float(syl.get('sure', 0.0))
            if len(a) >= 4 and su >= 60.0:
                counts[a] = counts.get(a, 0) + 1
            if 2 <= len(a) <= 3 and su >= 50.0:
                short_counts[a] = short_counts.get(a, 0) + 1
                if su > short_max_sure.get(a, 0.0):
                    short_max_sure[a] = su
            if len(a) >= 3 and su >= 65.0 and any(ch in VOWELS for ch in a):
                if su > all_voweled.get(a, ('', -1.0))[1]:
                    all_voweled[a] = (syl['text'], su)
            if prev_a and len(a) == 2 and su >= 70.0:
                after_prev[(prev_a, prev_join, a)] = after_prev.get((prev_a, prev_join, a), 0) + 1
                if idx_r + 1 < len(row) and not syl.get('join'):
                    nxt_a0 = _fold_alpha(row[idx_r + 1]['text'])
                    if nxt_a0:
                        tk_r = (prev_a, prev_join, a, nxt_a0)
                        trigrams[tk_r] = trigrams.get(tk_r, 0) + 1
            elif "'" in syl['text'] or '’' in syl['text']:
                parts_ap = re.split(r"['’]", syl['text'], maxsplit=1)
                if len(parts_ap) == 2 and su >= 70.0:
                    pa0, pa1 = _fold_alpha(parts_ap[0]), _fold_alpha(parts_ap[1])
                    if pa0 and len(pa1) == 2:
                        after_prev[(pa0, False, pa1)] = after_prev.get((pa0, False, pa1), 0) + 1
            prev_a, prev_join = a, bool(syl.get('join'))
    repeated = {w for w, c in counts.items() if c >= 2}
    short_rep = {w for w, c in short_counts.items() if c >= 2 and short_max_sure.get(w, 0.0) >= 60.0}
    for row in found:
        # 1. Row-leading clipped colon label (e.g. '[son:', '[2on:' -> 'Ison:' when clean 'Ison:' stands on the page).
        if row and colon_labels:
            t0 = row[0]['text'].strip()
            a0 = _fold_alpha(t0)
            if t0.endswith(':') and not t0[:1].isalpha() and len(a0) >= 2 and a0 not in colon_labels:
                hits_c = [lbl for k, (lbl, _) in colon_labels.items() if k.endswith(a0) and 1 <= len(k) - len(a0) <= 2]
                if len(hits_c) == 1:
                    row[0]['text'] = hits_c[0]
        prev_a, prev_join = '', False
        for idx_s, syl in enumerate(row):
            a = _fold_alpha(syl['text'])
            su = float(syl.get('sure', 0.0))
            # 2. 1-char repair on >=4-letter repeated words.
            if len(a) >= 4 and a not in repeated and repeated:
                hits = [r for r in repeated if len(r) == len(a) and sum(x != y for x, y in zip(a, r)) == 1]
                if len(hits) == 1:
                    syl['text'] = _apply_case(syl['text'], hits[0])
                    prev_a, prev_join = hits[0], bool(syl.get('join'))
                    continue
            # 3. Doubled-letter typo on low-confidence syllable matching a repeated short syllable (e.g. 'zoo(22)' -> 'zo').
            if len(a) >= 3 and su < 50.0 and a not in repeated and a not in short_rep:
                dedup = re.sub(r'(.)\1+', r'\1', a)
                if dedup != a and dedup in short_rep:
                    syl['text'] = _apply_case(syl['text'], dedup)
                    prev_a, prev_join = dedup, bool(syl.get('join'))
                    continue
            # 4. Vowelless >=4-letter token matching a sister-staff voweled word 1 char away (e.g. 'bkch' -> 'béch').
            if len(a) >= 4 and not any(ch in VOWELS for ch in a) and all_voweled:
                vhits = [
                    orig for k, (orig, _) in all_voweled.items()
                    if len(k) == len(a) and sum(x != y for x, y in zip(a, k)) == 1
                ]
                if len(vhits) == 1:
                    trail = ''.join(ch for ch in syl['text'] if ch in STOPS)
                    core = vhits[0].rstrip(STOPS)
                    syl['text'] = core + trail
                    prev_a, prev_join = _fold_alpha(core), bool(syl.get('join'))
                    continue
            # 5. Low-confidence 2-letter syllable after a repeated predecessor (matching join state) matching a
            #    strictly more frequent 2-letter partner 1 char away (e.g. "smert' yo(67)" -> "smert' vo").
            cur_ap = after_prev.get((prev_a, prev_join, a), 0)
            if prev_a and len(a) == 2 and su < 72.0 and cur_ap <= 1:
                phits = [
                    k2 for (k1, kj, k2), c in after_prev.items()
                    if k1 == prev_a and kj == prev_join and c >= 2 and c > cur_ap
                    and sum(x != y for x, y in zip(a, k2)) == 1
                ]
                if len(phits) == 1:
                    syl['text'] = _apply_case(syl['text'], phits[0])
                    prev_a, prev_join = phits[0], bool(syl.get('join'))
                    continue
            # 5b. Repeated-trigram context repair on non-English Latin transliteration rows:
            #     single-occurrence 2-letter token matching a strictly more frequent trigram elsewhere on page, or
            #     unique 3-letter typo (`'tih'`) matching a high-conf 4-letter word (`'tvih'`) in repeated refrains.
            if prev_a and len(a) == 2 and not syl.get('join') and cur_ap <= 1:
                nxt_tok = row[idx_s + 1] if (idx_s + 1 < len(row)) else None
                nxt_a = _fold_alpha(nxt_tok['text']) if nxt_tok else ''
                if nxt_a:
                    cur_tc = trigrams.get((prev_a, prev_join, a, nxt_a), 0)
                    tri_hits = [
                        b2 for (k1, kj, b2, n2), tc in trigrams.items()
                        if k1 == prev_a and kj == prev_join and n2 == nxt_a and tc > max(1, cur_tc)
                        and b2 != a and len(b2) == 2 and b2[0] == a[0] and sum(x != y for x, y in zip(a, b2)) == 1
                    ]
                    if len(set(tri_hits)) == 1:
                        rep2 = tri_hits[0]
                        syl['text'] = _apply_case(syl['text'], rep2)
                        prev_a, prev_join = rep2, bool(syl.get('join'))
                        continue
            if len(a) == 3 and not syl.get('join') and idx_s == 0 and short_counts.get(a, 0) <= 1 and all_voweled:
                hits_3_4 = [
                    k4 for k4, (_, su4) in all_voweled.items()
                    if len(k4) == 4 and su4 >= 85.0 and k4[0] == a[0] and k4[-1] == a[-1]
                    and _edit_dist(a, k4, 1) == 1
                ]
                if len(hits_3_4) == 1:
                    syl['text'] = _apply_case(syl['text'], hits_3_4[0])
                    prev_a, prev_join = hits_3_4[0], bool(syl.get('join'))
                    continue
            prev_a, prev_join = a, bool(syl.get('join'))


def _recover_gap_words(row: list[dict], others: list[list[dict]], known: dict[str, int],
                       band: dict) -> list[dict]:
    """Recovers short known words (e.g. 'a', 'to', 'ye', 'us') dropped in the winning reading when another
    reading of the same row read them cleanly strictly inside an empty horizontal gap between matching
    flanking words (or at the right end of the row)."""
    if not row or not others or not known:
        return row
    pairs = getattr(known, 'pairs', None) or frozenset()
    band_h = max(1.0, float(band.get('bottom', 0.0) - band.get('top', 0.0)))

    def letters(w: list[dict]) -> str:
        return ''.join(c for p in w for c in p['text'].lower() if c.isalpha())

    def overlaps_x(a0: float, a1: float, b0: float, b1: float) -> bool:
        ov = min(a1, b1) - max(a0, b0)
        return ov > 0.35 * min(max(1.0, a1 - a0), max(1.0, b1 - b0))

    words = _read_words(row)
    other_words = [_read_words(o) for o in others if o]
    # 1. Interior horizontal gaps between adjacent words (w_l, w_r).
    out: list[list[dict]] = []
    for i, w_l in enumerate(words):
        out.append(w_l)
        if i + 1 >= len(words):
            break
        w_r = words[i + 1]
        gx0, gx1 = w_l[-1]['x1'], w_r[0]['x0']
        if gx1 - gx0 < 0.70 * band_h:
            continue
        la, ra = letters(w_l), letters(w_r)
        if not la or not ra or (la, ra) in pairs:
            continue
        best_ins: tuple[float, dict] | None = None
        for ows in other_words:
            # Find flanking words in `ows` overlapping w_l (or its last syllable) and w_r (or its first syllable).
            li = next((k for k, w in enumerate(ows)
                       if overlaps_x(w[0]['x0'], w[-1]['x1'], w_l[0]['x0'], w_l[-1]['x1'])
                       or overlaps_x(w[-1]['x0'], w[-1]['x1'], w_l[-1]['x0'], w_l[-1]['x1'])), None)
            ri = next((k for k, w in enumerate(ows)
                       if overlaps_x(w[0]['x0'], w[-1]['x1'], w_r[0]['x0'], w_r[-1]['x1'])
                       or overlaps_x(w[0]['x0'], w[0]['x1'], w_r[0]['x0'], w_r[0]['x1'])), None)
            if li is None or ri is None or ri != li + 2:
                continue
            mid = ows[li + 1]
            if len(mid) != 1 or mid[0].get('join'):
                continue
            tok = mid[0]
            if tok['x0'] < gx0 - 0.15 * band_h or tok['x1'] > gx1 + 0.15 * band_h:
                continue
            ma = letters(mid)
            su = float(tok.get('sure', 0.0))
            cand_a = None
            score = 0.0
            if 1 <= len(ma) <= 4 and ma in known and (ma not in ('i', 'o') or tok['text'].strip(STOPS) == ma.upper()):
                pair_sc = int((la, ma) in pairs) + int((ma, ra) in pairs)
                if su >= 55.0 and (pair_sc >= 1 or (ma in ('a', 'to', 'of', 'in', 'is', 'on', 'ye', 'us') and su >= 65.0)):
                    cand_a, score = ma, pair_sc * 100.0 + su
            elif ma in ('lo', 'o') and ('to', ra) in pairs:
                cand_a, score = 'to', 80.0 + su
            if cand_a and (best_ins is None or score > best_ins[0]):
                fixed = dict(tok)
                if cand_a != ma:
                    fixed['text'] = _apply_case(tok['text'], cand_a)
                best_ins = (score, fixed)
        if best_ins is not None:
            out.append([best_ins[1]])

    # 2. Trailing missed short word strictly to the right of the last word (e.g. 'on [us.]', 'O [YE]', 'Might- [y,]').
    if out:
        last_w = out[-1]
        lx0, lx1 = last_w[0]['x0'], last_w[-1]['x1']
        la = letters(last_w)
        last_join = bool(last_w[-1].get('join'))
        best_tail: tuple[float, dict] | None = None
        for ows in other_words:
            li = next((k for k, w in enumerate(ows) if overlaps_x(w[0]['x0'], w[-1]['x1'], lx0, lx1)), None)
            if li is None or li + 1 >= len(ows):
                continue
            nxt_w = ows[li + 1]
            if len(nxt_w) != 1:
                continue
            tok = nxt_w[0]
            if tok['x0'] < lx1 - 0.10 * band_h:
                continue
            ta = letters(nxt_w)
            su = float(tok.get('sure', 0.0))
            joined_back = bool(
                last_join and ta and any(
                    ''.join(letters(w) for w in out[-k:]) + ta in known
                    for k in range(1, min(4, len(out)) + 1)
                )
            )
            if last_join and ta and joined_back and su >= 25.0:
                sc = 150.0 + su
                if best_tail is None or sc > best_tail[0]:
                    best_tail = (sc, dict(tok))
            elif not last_join and 2 <= len(ta) <= 4 and ta in known and (la, ta) in pairs and su >= 45.0:
                sc = 100.0 + su
                if best_tail is None or sc > best_tail[0]:
                    best_tail = (sc, dict(tok))
        if best_tail is not None:
            if last_join:
                out[-1].append(best_tail[1])
            else:
                out.append([best_tail[1]])
    return [p for w in out for p in w]


def _mend_cross_row(voice_rows: list[list[dict]], known: dict[str, int],
                    ways: dict[str, tuple[str, ...]] | None) -> None:
    """Repairs cross-system hyphenation and row-boundary word errors across consecutive rows of one voice."""
    if len(voice_rows) < 2 or not known:
        return
    pairs = getattr(known, 'pairs', None) or frozenset()
    nxt_map, prv_map = _pair_maps(known) if pairs else ({}, {})

    def letters(w: list[dict]) -> str:
        return ''.join(c for p in w for c in p['text'].lower() if c.isalpha())

    for r_prev, r_next in zip(voice_rows, voice_rows[1:]):
        if not r_prev or not r_next:
            continue
        pw = _read_words(r_prev)
        nw = _read_words(r_next)
        if not pw or not nw:
            continue
        tail_w = pw[-1]
        head_w = nw[0]
        tail_a = letters(tail_w)
        head_a = letters(head_w)
        if not tail_a or not head_a:
            continue
        open_tail = bool(tail_w[-1].get('join'))

        # 1. Hallucinated silent 'e' at open row end before '-ing'/'-ed' continuation
        #    (e.g. 're-joice-' + 'ing,' -> 're-joic-' + 'ing,').
        if open_tail and tail_a.endswith('e') and len(tail_a) >= 4 \
                and (tail_a + head_a) not in known and known.get(tail_a[:-1] + head_a, 0) >= 50:
            last_p = tail_w[-1]
            t_txt = last_p['text']
            e_pos = max((i for i, ch in enumerate(t_txt) if ch.lower() == 'e'), default=-1)
            if e_pos >= 0:
                last_p['text'] = t_txt[:e_pos] + t_txt[e_pos + 1:]
                continue

        # 2. Low-confidence open tail 1-char edit before OOV continuation (e.g. 'thy Her-(21)' + 'vant(s)' -> 'thy ser-').
        if open_tail and len(tail_w) == 1 and tail_w[0].get('sure', 0.0) < 40.0 \
                and (tail_a + head_a) not in known and head_a not in known:
            base_h = head_a[:-1] if head_a.endswith('s') and len(head_a) >= 4 else head_a
            prev_before = letters(pw[-2]) if len(pw) >= 2 else ''
            c_edits = []
            for k in known:
                if known.get(k, 0) < 100:
                    continue
                for h_try in (head_a, base_h):
                    if k.endswith(h_try) and len(k) == len(tail_a) + len(h_try):
                        pref_k = k[:len(tail_a)]
                        if sum(x != y for x, y in zip(tail_a, pref_k)) == 1:
                            c_edits.append((int((prev_before, k) in pairs), known[k], pref_k))
            if c_edits:
                c_edits.sort(reverse=True)
                uniq = {x[2] for x in c_edits if x[0] == c_edits[0][0]}
                if len(uniq) == 1:
                    tail_w[0]['text'] = _apply_case(tail_w[0]['text'], c_edits[0][2])
                    continue

        # 3. Broken multi-syllable tail before OOV continuation syllable
        #    (e.g. 'The O o-' + 'kos,' -> 'The-o-to-' + 'kos,', 'POOR IN PI- e' + 'RIT,' -> 'POOR IN SPI-' + 'RIT,').
        if ways and head_a not in known and len(head_w) == 1:
            # 3a. 3 separate/broken trailing tokens + head_a matching a 4-syl word (e.g. 'The O o-' + 'kos').
            if open_tail and len(pw) >= 3 and len(pw[-1]) == 1 and len(pw[-2]) == 1 and len(pw[-3]) == 1:
                p3 = [letters(pw[-3]), letters(pw[-2]), tail_a, head_a]
                hits4 = [
                    ws for wk, ws in ways.items()
                    if len(ws) == 4 and known.get(wk, 0) >= 200 and ws[3] == head_a
                    and sum(a == b for a, b in zip(p3, ws)) >= 3
                    and sum(_edit_dist(a, b, 1) for a, b in zip(p3, ws)) == 1
                ]
                if len(hits4) == 1:
                    ws = hits4[0]
                    for part_w, target_s in zip((pw[-3][0], pw[-2][0], pw[-1][0]), ws[:3]):
                        if _fold_alpha(part_w['text']) != target_s:
                            part_w['text'] = _apply_case(part_w['text'], target_s)
                        part_w['join'] = True
                    continue
            # 3b. Broken 2-part ending before continuation syllable (e.g. 'IN PI- e' + 'RIT,' -> 'IN SPI-' + 'RIT,').
            if len(pw) >= 2 and len(tail_w) == 2 and tail_w[0].get('join'):
                pa0 = _fold_alpha(tail_w[0]['text'])
                pa1 = _fold_alpha(tail_w[1]['text'])
                p_before = letters(pw[-2])
                if len(pa0) >= 2 and len(pa1) == 1 and pa1 not in ('a', 'i', 'o'):
                    hits2 = [
                        ws for wk, ws in ways.items()
                        if len(ws) == 2 and known.get(wk, 0) >= 200 and ws[1] == head_a
                        and _edit_dist(pa0, ws[0], 1) == 1
                        and (not p_before or (p_before, wk) in pairs)
                    ]
                    if len(hits2) == 1:
                        tail_w[0]['text'] = _apply_case(tail_w[0]['text'], hits2[0][0])
                        tail_w[0]['join'] = True
                        r_prev.pop()
                        continue
        if not open_tail and ways and len(pw) >= 3 and len(pw[-1]) == 1 and len(pw[-2]) == 1 \
                and len(head_w) == 1 and head_w[0].get('sure', 0.0) < 65.0:
            p_a2, p_a1 = letters(pw[-2]), tail_a
            p_prev3 = letters(pw[-3])
            nxt_h = letters(nw[1]) if len(nw) >= 2 else ''
            hits3x = [
                (wk, ws) for wk, ws in ways.items()
                if len(ws) == 3 and known.get(wk, 0) >= 150
                and ws[0] == p_a2 and ws[1] == p_a1 and ws[2] != head_a
                and (sorted(ws[2]) == sorted(head_a) or _edit_dist(head_a, ws[2], 1) == 1)
                and ((p_prev3 and (p_prev3, wk) in pairs) or (nxt_h and (wk, nxt_h) in pairs))
            ]
            if len(hits3x) == 1:
                ws = hits3x[0][1]
                pw[-2][0]['join'] = True
                pw[-1][0]['join'] = True
                head_w[0]['text'] = _apply_case(head_w[0]['text'], ws[2])
                continue
        if not open_tail and ways and len(tail_w) >= 2 and len(head_w) == 1 and head_a not in known:
            t_alphas = [letters([p]) for p in tail_w]
            p_prev_cr = letters(pw[-2]) if len(pw) >= 2 else ''
            nxt_cr = letters(nw[1]) if len(nw) >= 2 else ''
            hits_cr = [
                (wk, ws) for wk, ws in ways.items()
                if len(ws) == len(tail_w) + 1 and known.get(wk, 0) >= 150 and ws[-1] == head_a
                and sum(a != b for a, b in zip(t_alphas, ws[:-1])) == 1
                and sum(_edit_dist(a, b, 1) for a, b in zip(t_alphas, ws[:-1])) == 1
                and ((p_prev_cr and (p_prev_cr, wk) in pairs) or (nxt_cr and (wk, nxt_cr) in pairs))
            ]
            if not hits_cr and len(head_a) >= 3:
                hits_cr = [
                    (wk, ws) for wk, ws in ways.items()
                    if len(ws) == len(tail_w) + 1 and known.get(wk, 0) >= 300 and ws[-1] == head_a
                    and sum(a != b for a, b in zip(t_alphas, ws[:-1])) == 1
                    and sum(_edit_dist(a, b, 1) for a, b in zip(t_alphas, ws[:-1])) == 1
                ]
            if len(hits_cr) == 1:
                for tp_w, ta_cur, wa_tgt in zip(tail_w, t_alphas, hits_cr[0][1][:-1]):
                    if ta_cur != wa_tgt:
                        tp_w['text'] = _apply_case(tp_w['text'], wa_tgt)
                tail_w[-1]['join'] = True
                continue

        # 4. Row-final low-confidence 'I' between prev word and next row's opening word
        #    (e.g. 'WOR-SHIP I(16)' + 'FA-THER' -> 'WOR-SHIP THE' + 'FA-THER').
        if not open_tail and len(tail_w) == 1 and tail_a == 'i' and tail_w[0].get('sure', 0.0) < 25.0 \
                and len(pw) >= 2 and head_a in known:
            prev_before = letters(pw[-2])
            if prev_before and (prev_before, 'i') not in pairs and ('i', head_a) not in pairs:
                c_end = [
                    c for c in (nxt_map.get(prev_before, set()) & prv_map.get(head_a, set()))
                    if known.get(c, 0) >= 500 and c in ('the', 'to', 'of', 'in', 'is')
                ]
                if len(c_end) == 1:
                    row_up = tail_w[0]['text'].isupper() and any(ch.isupper() for ch in pw[-2][0]['text'])
                    tail_w[0]['text'] = c_end[0].upper() if row_up else _apply_case(tail_w[0]['text'], c_end[0])
                    continue


def _split_upper_crop(src: np.ndarray, top_in_src: float, bot_in_src: float, space: float) -> tuple[np.ndarray, float] | None:
    """For tall polyphonic lyric bands with vertically stacked voices on part or all of the system, locates the
    horizontal white valley and masks out only connected components strictly below the split line (keeping both
    the upper voice and any vertically centered shared text intact)."""
    h_b = bot_in_src - top_in_src
    if src.size == 0 or h_b < 1.80 * space:
        return None
    y0 = max(0, int(round(top_in_src)))
    y1 = min(src.shape[0], int(round(bot_in_src)) + 1)
    h = y1 - y0
    w = src.shape[1]
    if h < 12 or w < 12:
        return None
    k = max(3, int(round(0.12 * space)) | 1)
    lo, hi = int(0.30 * h), int(0.70 * h)
    if hi <= lo:
        return None
    best_v: tuple[float, int] | None = None
    for sl in (slice(0, w), slice(0, max(1, w // 2)), slice(max(0, w // 2), w)):
        prof = (src[y0:y1, sl] < 160).sum(axis=1).astype(np.float32)
        smooth = np.convolve(prof, np.ones(k, dtype=np.float32) / k, mode='same')
        v_rel = lo + int(np.argmin(smooth[lo:hi]))
        top_peak = float(smooth[:v_rel].max()) if v_rel > 0 else 0.0
        bot_peak = float(smooth[v_rel + 1:].max()) if v_rel + 1 < h else 0.0
        mn = min(top_peak, bot_peak)
        valley = float(smooth[v_rel])
        if mn >= 1.2 * space and valley <= 0.35 * mn:
            ratio = valley / mn
            if best_v is None or ratio < best_v[0]:
                best_v = (ratio, y0 + v_rel)
    if best_v is None:
        return None
    split_y = best_v[1]
    cleaned = src.copy()
    inv = (cleaned < 175).astype(np.uint8)
    cnt, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    for c in range(1, cnt):
        if int(stats[c, cv2.CC_STAT_TOP]) >= split_y - 2:
            cleaned[lab == c] = 255
    ys = np.where((cleaned < 175).any(axis=1))[0]
    if ys.size == 0:
        return None
    pad = int(round(0.30 * space))
    c0 = max(0, int(ys[0]) - pad)
    c1 = min(cleaned.shape[0], int(ys[-1]) + pad + 1)
    upper = cleaned[c0:c1]
    upper_h = max(1.0, float(split_y - y0))
    return (upper, upper_h) if upper.size > 0 else None


def _chunk_band(src: np.ndarray, top_in_src: float, bot_in_src: float, first: int,
                tall: int, folder: str, name: str, files: str | None = None) -> list[tuple[str, float, float, float]]:
    """Segments a slur/melisma-crossed lyric band into clean horizontal word clusters and OCRs each cluster."""
    h_b = max(1.0, bot_in_src - top_in_src)
    if src.size == 0:
        return []
    pad_v = int(round(0.35 * h_b))
    v0 = max(0, int(round(top_in_src)) - pad_v)
    v1 = min(src.shape[0], int(round(bot_in_src)) + pad_v + 1)
    if v1 <= v0:
        return []
    band_src = src[v0:v1]
    inv = (band_src < 170).astype(np.uint8)
    b0 = max(0, int(round(top_in_src - v0)) - 2)
    b1 = min(inv.shape[0], int(round(bot_in_src - v0)) + 3)
    cnt, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    clean_inv = np.zeros_like(inv)
    letter_boxes: list[tuple[int, int, int, int]] = []
    dash_xs: list[tuple[float, float]] = []
    for k in range(1, cnt):
        x, y, w, h, area = (int(v) for v in stats[k])
        cy = y + h / 2.0
        if y + h < b0 + 0.15 * h_b or y > b1 - 0.15 * h_b:
            continue
        if 0.18 * h_b <= w <= 1.20 * h_b and h <= 0.25 * h_b and b0 + 0.20 * h_b <= cy <= b1 - 0.10 * h_b:
            dash_xs.append((float(first + x), float(first + x + w)))
            continue
        if w > 2.4 * h_b and w > 3.0 * max(1, h):
            continue
        if h < 0.35 * h_b and w < 0.35 * h_b:
            continue
        if h > 1.35 * h_b and w <= 0.25 * h_b:
            continue
        if h > 1.55 * h_b:
            continue
        in_band = int(((lab[b0:b1, x:x + w] == k) & (inv[b0:b1, x:x + w] > 0)).sum()) if b1 > b0 else 0
        if in_band < 0.55 * area:
            continue
        letter_boxes.append((x, y, x + w, y + h))
        clean_inv[lab == k] = 1
    if not letter_boxes:
        return []
    letter_boxes.sort()
    clusters: list[tuple[int, int, int, int]] = []
    for x0, y0, x1, y1 in letter_boxes:
        if clusters and x0 - clusters[-1][2] <= 0.90 * h_b:
            c = clusters[-1]
            clusters[-1] = (min(c[0], x0), min(c[1], y0), max(c[2], x1), max(c[3], y1))
        else:
            clusters.append((x0, y0, x1, y1))
    if len(clusters) > 24:
        return []
    clean_img = np.where(clean_inv > 0, band_src, 255).astype(np.uint8)
    scale = float(tall) / h_b
    edge = tall // 2
    out: list[tuple[str, float, float, float]] = []
    # Stitch all cleaned clusters horizontally onto a single padded strip with wide white spacers
    # so Tesseract runs once per band instead of spawning up to 24 separate subprocesses.
    strips: list[np.ndarray] = []
    slots: list[tuple[int, int, int]] = []  # (slot_x0, slot_x1, px0)
    spacer_w = max(tall, int(round(1.6 * tall)))
    cur_x = edge
    strip_h = 0
    raw_Subs: list[tuple[int, np.ndarray]] = []
    for cx0, _, cx1, _ in clusters:
        px0 = max(0, cx0 - int(0.35 * h_b))
        px1 = min(clean_img.shape[1], cx1 + int(0.35 * h_b))
        sub = clean_img[:, px0:px1]
        if sub.size == 0:
            continue
        sc_sub = sub if scale == 1.0 else _resize_scaled(sub, scale)
        if sc_sub.size == 0:
            continue
        strip_h = max(strip_h, sc_sub.shape[0])
        raw_Subs.append((px0, sc_sub))
    if not raw_Subs or strip_h <= 0:
        return []
    spacer = np.full((strip_h, spacer_w), 255, dtype=np.uint8)
    for idx_s, (px0, sc_sub) in enumerate(raw_Subs):
        if idx_s > 0:
            strips.append(spacer)
            cur_x += spacer_w
        if sc_sub.shape[0] < strip_h:
            pad_b = np.full((strip_h - sc_sub.shape[0], sc_sub.shape[1]), 255, dtype=np.uint8)
            sc_sub = np.vstack([sc_sub, pad_b])
        sw = sc_sub.shape[1]
        slots.append((cur_x, cur_x + sw, px0))
        strips.append(sc_sub)
        cur_x += sw
    stitched = cv2.copyMakeBorder(np.hstack(strips), edge, edge, edge, edge, cv2.BORDER_CONSTANT, value=255)
    for text, left, right, sure in _line(stitched, folder, f'{name}_all', files):
        mid_x = 0.5 * (left + right)
        s_x0, s_x1, px0 = min(
            slots,
            key=lambda s: 0.0 if s[0] <= mid_x <= s[1] else min(abs(mid_x - s[0]), abs(mid_x - s[1])),
        )
        cl_l = max(float(s_x0), float(left))
        cl_r = min(float(s_x1), max(cl_l + 1.0, float(right)))
        out.append((text, first + px0 + (cl_l - s_x0) / scale, first + px0 + (cl_r - s_x0) / scale, sure))
    return _dashed(out, dash_xs) if dash_xs else out


def _keep_lyric_case(row: list[dict], words: list[tuple[str, float, float, float]]) -> None:
    """Keep Tesseract case when the printed letters and positions agree with lowercase LyricNet."""
    prior = [(text.strip('-'), left, right) for text, left, right, _ in words if any(c.isalpha() for c in text)]
    if len(row) != len(prior):
        return
    for piece, (text, left, right) in zip(row, prior):
        if piece['text'].lower() != text.lower():
            return
        common = min(piece['x1'], right) - max(piece['x0'], left)
        if 2 * common <= max(piece['x1'] - piece['x0'], right - left):
            return
    for piece, (text, _, _) in zip(row, prior):
        if piece['text'].islower() and (text.istitle() or text.isupper()):
            piece['text'] = text


def _pick(read, grey: np.ndarray, band: dict, known: dict[str, int], mend: bool = True,
          ways: dict[str, tuple[str, ...]] | None = None, more: tuple[int, ...] = ()) -> list[dict]:
    """The syllables of a row from the reading that fits best. `read(size)` gives Tesseract's words at one size.
    With `ways` the words are parted into syllables as the list of words parts them. `more` are the sizes of a
    second look, read after the others where no reading is whole (a size under 0: the picture without the ink that
    crosses the row, see CROSS and CROSS_LIST; a size from SECOND on: the second language file, see SECOND; a size
    under -FEW_SIZE: the picture without the dashes of a row of few words, last and only where no reading is a row,
    see FEW_DASHES)."""
    best: tuple[list[dict], float] | None = None
    rows: list[list[dict]] = []
    chunk_rows: list[list[dict]] = []
    firsts: set[str] = set()       # the words that the list lacks, as the first file read them
    firm: set[str] | None = None   # those of them that every size of the first file read alike
    same: list[set[str]] = []

    def alike() -> set[str]:
        # The words that every reading of the row holds with the same letters (see MEND_ALIKE), read when first asked.
        if not same:
            sizes = (HIGH,) + tuple(AGAIN or ()) + (tuple(size for size in more if size > 0) if MEND_ALIKE > 1 else ())
            if len(sizes) > 2 and _ocr_workers() > 1:
                with ThreadPoolExecutor(max_workers=min(4, len(sizes) - 1)) as _al_ex:
                    for _f in [_al_ex.submit(read, sz) for sz in sizes[1:]]:
                        _f.result()
            bare = (lambda words: _no_bow(words, grey, band, known)) if BOW and known and mend else (lambda words: words)
            same.append(set.intersection(*(
                {''.join(sign for part in word for sign in part['text'].lower() if sign.isalpha())
                 for word in _read_words(_syllables(bare(read(size)), known, band['bottom'] - band['top']))} for size in sizes)))
        return same[0]

    def short(text: str, left: float, right: float) -> bool:
        # A short word that every reading of the row holds with the same letters in its columns (see SURE_ALIKE).
        sizes = (HIGH,) + tuple(AGAIN or ()) + tuple(size for size in more if size > 0)
        if not (SECOND and any(size >= SECOND for size in sizes)):
            return False
        letters = ''.join(sign for sign in text.lower() if sign.isalpha())
        return all(any(''.join(sign for sign in other.lower() if sign.isalpha()) == letters
                       and min(right, last) - max(left, first) > 0.5 * min(right - left, last - first)
                       for other, first, last, _ in read(size)) for size in sizes)

    raw_passed = False
    only_ln = False
    for number, size in enumerate((HIGH,) + tuple(AGAIN or ()) + tuple(more)):
        if only_ln and size > -ENH_LYRICNET:
            continue
        if FEW_DASHES and -ENH_SPLIT < size < -FEW_SIZE and best is not None and best[1] >= 0:
            continue          # a row without its dashes is read only where no other reading is a row (see FEW_DASHES)
        if number == 1 + len(AGAIN or ()):
            raw_passed = (best is not None and best[1] >= ROW) if ROW is not None else (best is not None and best[1] >= 0)
        if not known and raw_passed and -FEW_SIZE < size <= -ENH_CLAHE:
            continue
        if not known and -ENH_LYRICNET < size <= -ENH_NOMUSIC:
            continue
        if not known and -ENH_CLAHE < size < 0 and best is not None and best[1] >= 0:
            has_bar_punct = any(
                any(c in '|[]{}' for c in s.get('text', ''))
                or ('/' in s.get('text', '') and any(ch.isalpha() for ch in s.get('text', '')))
                for s in best[0]
            )
            if _row_sure(best[0]) >= 82.0 and not has_bar_punct:
                continue
        if -ENH_CHUNK < size <= -ENH_SPLIT:
            # Lazy upper-baseline split for vertically stacked polyphonic lyric bands (only when failed or >=4 OOV chars).
            if best is not None and best[1] >= 0:
                if known:
                    h_old, t_old = _held(best[0], known)
                    if (t_old - h_old) < 4:
                        continue
                elif raw_passed:
                    continue
            elif not rows and not band.get('few') and sum(sum(c.isalpha() for c in t) for t, _, _, _ in read(HIGH)) == 0:
                continue
        def _has_tess_junk(eval_r: list[dict]) -> bool:
            for idx_j, s_j in enumerate(eval_r):
                t_j = s_j.get('text', '')
                if any(ch in '@#$%^&*=+<>~\\{}/|“”‘"' or ord(ch) > 127 for ch in t_j):
                    return True
                if ('[' in t_j or ']' in t_j) and sum(c.isalpha() for c in t_j) < 2:
                    return True
                if any(a.islower() and b.isupper() for a, b in zip(t_j, t_j[1:])) \
                        or any(a.isupper() and b.isupper() and c.islower() for a, b, c in zip(t_j, t_j[1:], t_j[2:])):
                    return True
                if idx_j > 0 and eval_r[idx_j - 1].get('join') and t_j[:1].isupper() \
                        and any(c.islower() for c in eval_r[idx_j - 1].get('text', '')):
                    return True
                t_st = t_j.strip(STOPS)
                if t_st.count("'") + t_st.count("’") >= 2:
                    return True
                if known and re.match(r"^[A-Za-z]['’][A-Za-z]$", t_st):
                    t_low = t_st.lower().replace("’", "'")
                    a_j = ''.join(c for c in t_low if c.isalpha())
                    if a_j in known and t_low not in ("i'm", "i'd"):
                        return True
                if known and re.match(r"^[A-Za-z]{2,}['’][A-Za-z]$", t_st):
                    t_low = t_st.lower().replace("’", "'")
                    if t_low.split("'")[-1] not in ('s', 'd', 't'):
                        return True
                if known and re.match(r"^[A-Za-z]['’][A-Za-z]{2,}$", t_st):
                    a_j = ''.join(c for c in t_j.lower() if c.isalpha())
                    if a_j in known and t_j.lower().strip(STOPS).split("'")[0].split("’")[0] not in ('o', 'i', 'l', 'd'):
                        return True
            return False

        crisp_page = bool(band.get('crisp_page'))

        def _has_leading_stray_1let(eval_r: list[dict]) -> bool:
            if len(eval_r) < 2 or eval_r[0].get('join'):
                return False
            t0 = eval_r[0].get('text', '').strip(STOPS + '"\'‘’“”')
            a0 = ''.join(c for c in t0.lower() if c.isalpha())
            if len(a0) != 1 or a0 not in ('a', 'o'):
                return False
            if float(eval_r[0].get('sure', 100.0)) < 60.0:
                return True
            t1 = eval_r[1].get('text', '').strip(STOPS + '"\'‘’“”')
            a1 = ''.join(c for c in t1.lower() if c.isalpha())
            if t0 in ('A', 'a') and t1 and (
                t1[:1].isupper() or a1 in ('bless', 'praise', 'let', 'come', 'sing', 'rejoice', 'magnify', 'shine', 'glory')
            ):
                return True
            return False

        def _has_bad_hyph(eval_r: list[dict]) -> bool:
            if not (ways and known):
                return False
            parted_h = getattr(ways, 'parted', set())
            for w_h in _read_words(eval_r):
                if len(w_h) >= 2:
                    syls_a = tuple(''.join(c for c in p['text'].lower() if c.isalpha()) for p in w_h)
                    wh_a = ''.join(syls_a)
                    if wh_a in known:
                        if wh_a not in ways and wh_a not in parted_h:
                            return True
                        if wh_a in ways and len(syls_a) == len(ways[wh_a]) and syls_a != ways[wh_a]:
                            return True
            return False

        bh_pk = max(1.0, float(band.get('bottom', 0.0) - band.get('top', 0.0)))
        dropped_tail_x0 = None
        if best is not None and best[0]:
            last_bx1 = float(best[0][-1]['x1'])
            tail_toks = [float(l) for t, l, r, _ in read(HIGH) if any(c.isalpha() for c in t) and float(l) > last_bx1 + 0.3 * bh_pk]
            if tail_toks:
                dropped_tail_x0 = min(tail_toks)
        has_unread_tail = (dropped_tail_x0 is not None) or bool(_unread(read(HIGH), grey, band))

        if best is not None and best[1] >= 0 and known and mend and size > -ENH_LYRICNET:
            h_old_g, t_old_g = _held(best[0], known)
            oov_old_g = t_old_g - h_old_g
            s_old_g = _row_sure(best[0])
            min_s_g = min((float(s.get('sure', 0.0)) for s in best[0]), default=0.0)
            heads_g = getattr(known, 'heads', None) or {}
            last_w_g = ''.join(c for p in _read_words(best[0])[-1] for c in p['text'].lower() if c.isalpha()) if best[0] else ''
            bad_open_g = bool(best[0]) and bool(best[0][-1].get('join')) and bool(last_w_g) and last_w_g not in heads_g
            if (t_old_g >= 6 and oov_old_g == 0 and not _has_tess_junk(best[0]) and not bad_open_g
                    and not _has_leading_stray_1let(best[0]) and not _has_bad_hyph(best[0])
                    and not has_unread_tail):
                if size < 0 and ((s_old_g >= 86.0 and min_s_g >= 58.0) or (t_old_g >= 8 and s_old_g >= 68.0 and min_s_g >= 45.0)):
                    continue
                if number >= 1 and ((s_old_g >= 90.0 and min_s_g >= 65.0) or (t_old_g >= 8 and s_old_g >= 74.0 and min_s_g >= 52.0)):
                    continue
            if oov_old_g <= 1 and ((s_old_g >= 84.0) or (t_old_g >= 8 and s_old_g >= 68.0)) and not _has_tess_junk(best[0]) and not has_unread_tail:
                if size in tuple(-sz for sz in (AGAIN or ())) or (-ENH_STRETCH < size <= -ENH_OTSU):
                    continue
            if -FEW_SIZE <= size <= -ENH_STRETCH and oov_old_g < 2 and not has_unread_tail:
                continue

        if size <= -ENH_LYRICNET:
            # Lazy local pure-NumPy LyricNet CTC reader: skip on genuinely crisp clean-scan rows
            # (zero OOV, clean hyphenation, no stray leading 1-letter artifact, and high Tesseract confidence).
            if best is not None and best[1] >= 0:
                if known:
                    h_old, t_old = _held(best[0], known)
                    oov_old = t_old - h_old
                    s_old_sk = _row_sure(best[0])
                    min_s_sk = min((float(s.get('sure', 0.0)) for s in best[0]), default=0.0)
                    heads_sk = getattr(known, 'heads', None) or {}
                    last_w_sk = ''.join(c for p in _read_words(best[0])[-1] for c in p['text'].lower() if c.isalpha()) if best[0] else ''
                    bad_open_sk = bool(best[0]) and bool(best[0][-1].get('join')) and bool(last_w_sk) and last_w_sk not in heads_sk
                    if crisp_page:
                        if t_old >= 6 and oov_old == 0 and not _has_tess_junk(best[0]) and not bad_open_sk and not has_unread_tail \
                                and (s_old_sk >= 84.0 or (s_old_sk >= 76.0 and min_s_sk >= 60.0)):
                            continue
                    else:
                        if t_old >= 6 and oov_old == 0 and not _has_tess_junk(best[0]) and not bad_open_sk and not has_unread_tail \
                                and not _has_leading_stray_1let(best[0]) and not _has_bad_hyph(best[0]) \
                                and s_old_sk >= 90.0 and min_s_sk >= 65.0:
                            continue
                if not (known and mend):
                    def _is_garbled_tok(t_s: str) -> bool:
                        if any(ch in '@#$%^&*=+<>~\\{}/|“”' for ch in t_s):
                            return True
                        if any(ch.isdigit() for ch in t_s) and any(ch.isalpha() for ch in t_s):
                            return True
                        if any(a.islower() and b.isupper() for a, b in zip(t_s, t_s[1:])):
                            return True
                        return False
                    junk_n = sum(1 for s in best[0] if _is_garbled_tok(s.get('text', '')))
                    has_long_unhyph = any(
                        not s.get('join') and sum(c.isalpha() for c in s.get('text', '')) >= 6
                        for s in best[0]
                    )
                    if junk_n < 1 and _row_sure(best[0]) >= 86.0 and not has_long_unhyph:
                        continue
        elif -ENH_LYRICNET < size <= -ENH_DESKEW:
            # Lazy cursive/italic deskew fallback: only when previous readings failed (and at least one initial pass
            # saw actual letters), or on an English/mended row that still has >=3 OOV chars.
            if best is not None and best[1] >= 0:
                if known and mend:
                    h_old, t_old = _held(best[0], known)
                    if (t_old - h_old) < 3:
                        continue
                else:
                    continue
            elif not rows and sum(sum(c.isalpha() for c in t) for t, _, _, _ in read(HIGH)) == 0:
                continue
        elif -ENH_DESKEW < size <= -ENH_NOMUSIC:
            # Lazy notehead/stem/barline-masked crop: only when previous readings failed, or on an English/mended
            # row that still has >=3 OOV chars.
            if best is not None and best[1] >= 0:
                if known and mend:
                    h_old, t_old = _held(best[0], known)
                    if (t_old - h_old) < 3:
                        continue
                else:
                    continue
            elif not rows and not band.get('few') and sum(sum(c.isalpha() for c in t) for t, _, _, _ in read(HIGH)) == 0:
                continue
        elif -FEW_SIZE <= size <= -ENH_STRETCH:
            if best is None or best[1] < 0:
                continue
        elif -ENH_NOMUSIC < size <= -ENH_CHUNK:
            # Lazy word-cluster OCR fallback: only invoke when normal passes failed (with real ink/letter evidence),
            # on sparse 'few' bands, when severe OOV garbage remains (slur/tie-crossed melismatic bands), or on a
            # non-English band where unchunked `--psm 7` dropped over half the horizontal band span.
            if best is not None and best[1] >= 0:
                if known:
                    h_old, t_old = _held(best[0], known)
                    if not band.get('few') and (t_old - h_old) < 5:
                        continue
                elif raw_passed:
                    if not band.get('non_eng'):
                        continue
                    if band.get('band_lang') != 'ara':
                        b_sp = float(band['x1'] - band['x0'])
                        sp_px = max(1.0, float(band.get('space', 20.0)))
                        r_sp = (float(best[0][-1]['x1']) - float(best[0][0]['x0'])) if best[0] else 0.0
                        best_su_chk = _row_sure(best[0])
                        min_su_chk = min((float(s.get('sure', 100.0)) for s in best[0]), default=100.0)
                        has_bp_chk = any(any(c in '|[]{}' for c in s.get('text', '')) for s in best[0])
                        has_gap_join = any(
                            best[0][k].get('join') and (float(best[0][k + 1]['x0']) - float(best[0][k]['x1']) > 3.0 * sp_px)
                            for k in range(len(best[0]) - 1)
                        )
                        need_chunk = (
                            (b_sp > 6.0 * sp_px and r_sp < 0.42 * b_sp)
                            or best_su_chk < 88.0
                            or min_su_chk < 65.0
                            or has_bp_chk
                            or has_gap_join
                        )
                        if not need_chunk:
                            continue
            elif not band.get('non_eng') and not rows and not band.get('few') \
                    and sum(sum(c.isalpha() for c in t) for t, _, _, _ in read(HIGH)) == 0:
                continue
        again = size < 0 or bool(SECOND and size >= SECOND)      # a second look: another picture or another file
        second = again and size > 0
        row, fit, whole = _text_row(read(size), grey, band, known, mend, again and (best is None or best[1] < 0),
                                    mending=bool(SECOND_MEND) or not second, agreed=firsts if second else frozenset(),
                                    first_file=not second,
                                    alike=alike if MEND_ALIKE and known else None,
                                    short=short if SURE_ALIKE and known and (SURE_ALIKE > 1 or not second) else None,
                                    ways=ways,
                                    is_lyricnet=(size <= -ENH_LYRICNET))
        lacking = _lacking(row, known)
        if -ENH_CHUNK < size <= -ENH_SPLIT:
            if fit < 0:
                continue
            force_split = False
            if known:
                row_eval = _mend_hyphenated([dict(s) for s in row], known, ways, band.get('carried', '')) if (mend and ways) else row
                if ONE and ways and mend:
                    row_eval = _whole(row_eval, known, ways, bar_xs=band.get('bar_xs'))
                h_new, t_new = _held(row_eval, known)
                if best is None or best[1] < 0:
                    if h_new < 4 or (t_new - h_new) > 3:
                        continue
                else:
                    old_eval = _mend_hyphenated([dict(s) for s in best[0]], known, ways, band.get('carried', '')) if (mend and ways) else best[0]
                    if ONE and ways and mend:
                        old_eval = _whole(old_eval, known, ways, bar_xs=band.get('bar_xs'))
                    h_old, t_old = _held(old_eval, known)
                    if h_new >= h_old + 2 and (t_new - h_new) < (t_old - h_old):
                        force_split = True
                    elif h_new < h_old + 2 or (t_new - h_new) > (t_old - h_old):
                        continue
            if force_split:
                best = (row, max(fit, best[1] + 0.01) if best is not None else fit)
                rows.append(row)
                continue
        elif -ENH_NOMUSIC < size <= -ENH_CHUNK:
            if fit < 0:
                continue
            force_chunk = False
            if known:
                row_eval = _mend_hyphenated([dict(s) for s in row], known, ways, band.get('carried', '')) if (mend and ways) else row
                if ONE and ways and mend:
                    row_eval = _whole(row_eval, known, ways, bar_xs=band.get('bar_xs'))
                h_new, t_new = _held(row_eval, known)
                words_new = [''.join(ch for p in w for ch in p['text'].lower() if ch.isalpha()) for w in _read_words(row_eval)]
                has_real_word = any(len(w) >= 2 and w in known for w in words_new)
                if best is None or best[1] < 0:
                    if h_new < 4 or (t_new - h_new) > 2 or not has_real_word:
                        continue
                else:
                    old_eval = _mend_hyphenated([dict(s) for s in best[0]], known, ways, band.get('carried', '')) if (mend and ways) else best[0]
                    if ONE and ways and mend:
                        old_eval = _whole(old_eval, known, ways, bar_xs=band.get('bar_xs'))
                    h_old, t_old = _held(old_eval, known)
                    low_sure_few = bool(band.get('few')) and any(s.get('sure', 0.0) < 25.0 for s in best[0])
                    if low_sure_few and h_new >= 4 and (t_new - h_new) == 0 and has_real_word \
                            and row and min(s.get('sure', 0.0) for s in row) >= 70.0:
                        force_chunk = True
                    elif h_new >= h_old + 3 and (t_new - h_new) <= (t_old - h_old) - 4 \
                            and _row_sure(row) >= _row_sure(best[0]) + 5.0:
                        force_chunk = True
                    elif h_new < h_old + 2 or (t_new - h_new) >= (t_old - h_old):
                        if row and has_real_word:
                            rows.append(row)
                            chunk_rows.append(row)
                        continue
            if force_chunk:
                best = (row, max(fit, best[1] + 0.01) if best is not None else fit)
                rows.append(row)
                chunk_rows.append(row)
                continue
        elif size <= -ENH_LYRICNET:
            # Pure-NumPy LyricNet CTC handwritten reader: rescue dropped rows, improve held lexicon
            # coverage or confidence on imperfect/handwritten rows, and supply word candidates for fusion.
            if fit < 0:
                continue
            if known and mend:
                # LyricNet's alphabet is lowercase-only, so standalone 'i' is the English pronoun 'I'
                # (must not be deleted later by Tesseract's SMALL_I noise filter).
                for _idx_ln, _s_ln in enumerate(row):
                    _s_ln['from_lyricnet'] = True
                    if _s_ln.get('text', '').strip(STOPS) == 'i' and not _s_ln.get('join') \
                            and not (_idx_ln > 0 and row[_idx_ln - 1].get('join')):
                        _s_ln['text'] = _s_ln['text'].replace('i', 'I', 1)
            force_ln = False
            if known and mend:
                row_eval = _mend_hyphenated([dict(s) for s in row], known, ways, band.get('carried', '')) if ways else row
                if ONE and ways:
                    row_eval = _whole(row_eval, known, ways, bar_xs=band.get('bar_xs'))
                h_new, t_new = _held(row_eval, known)
                carried_ln = band.get('carried', '')
                heads_ln = getattr(known, 'heads', None) or {}
                h_new += _carried_on(row_eval, known, carried_ln)
                words_new = [''.join(ch for p in w for ch in p['text'].lower() if ch.isalpha()) for w in _read_words(row_eval)]
                if words_new and words_new[-1] not in known and len(words_new[-1]) >= 2 and words_new[-1] in heads_ln:
                    h_new += len(words_new[-1])
                h_new = min(h_new, t_new)
                has_real_word = any(len(w) >= 2 and w in known for w in words_new)
                if best is None or best[1] < 0:
                    s_new_r = _row_sure(row)
                    oov_new_r = t_new - h_new
                    max_w_len = max((len(w) for w in words_new if w in known), default=0)
                    max_any_len = max((len(w) for w in words_new), default=0)
                    ultra_lit = (s_new_r >= 94.0 and len(row) >= 3 and t_new >= 5 and max_any_len >= 5)
                    if not ultra_lit:
                        if not has_real_word or s_new_r < 82.0 or oov_new_r > max(2, t_new // 4):
                            continue
                        if not ((h_new >= 8 and max_w_len >= 3) or (h_new >= 4 and max_w_len >= 4 and s_new_r >= 88.0)):
                            continue
                    force_ln = True
                else:
                    old_eval = _mend_hyphenated([dict(s) for s in best[0]], known, ways, band.get('carried', '')) if ways else best[0]
                    if ONE and ways:
                        old_eval = _whole(old_eval, known, ways, bar_xs=band.get('bar_xs'))
                    h_old, t_old = _held(old_eval, known)
                    h_old += _carried_on(old_eval, known, carried_ln)
                    words_old = [''.join(ch for p in w for ch in p['text'].lower() if ch.isalpha()) for w in _read_words(old_eval)]
                    if words_old and words_old[-1] not in known and len(words_old[-1]) >= 2 and words_old[-1] in heads_ln:
                        h_old += len(words_old[-1])
                    h_old = min(h_old, t_old)
                    oov_new, oov_old = t_new - h_new, t_old - h_old
                    s_new, s_old = _row_sure(row), _row_sure(best[0])
                    min_s_old = min((float(s.get('sure', 0.0)) for s in best[0]), default=0.0)
                    min_s_new = min((float(s.get('sure', 0.0)) for s in row), default=0.0)
                    old_has_junk = _has_tess_junk(best[0])
                    old_has_stray_lead = _has_leading_stray_1let(old_eval) or _has_leading_stray_1let(best[0])
                    new_has_stray_lead = _has_leading_stray_1let(row_eval) or _has_leading_stray_1let(row)
                    old_open_bad = (
                        bool(old_eval) and bool(old_eval[-1].get('join')) and bool(words_old)
                        and words_old[-1] not in heads_ln and bool(words_new) and words_new[-1] in heads_ln
                    )
                    old_bad_hyph = _has_bad_hyph(old_eval)
                    new_bad_hyph = _has_bad_hyph(row_eval)
                    old_crisp = (oov_old == 0 and t_old >= 6 and not old_has_junk and not old_open_bad
                                 and (
                                     (crisp_page and ((s_old >= 84.0 and min_s_old >= 45.0) or (s_old >= 76.0 and min_s_old >= 60.0)))
                                     or (not crisp_page and not old_has_stray_lead and not old_bad_hyph
                                         and s_old >= 90.0 and min_s_old >= 65.0)
                                 ))
                    drops_syl = (len(row_eval) < len(old_eval) and t_old > 0 and oov_old <= 1
                                 and s_old >= 80.0 and not old_has_junk and not old_open_bad
                                 and not (not crisp_page and old_has_stray_lead and not new_has_stray_lead and len(row_eval) >= len(old_eval) - 1))
                    old_span = (float(best[0][-1]['x1']) - float(best[0][0]['x0'])) if best[0] else 0.0
                    new_span = (float(row[-1]['x1']) - float(row[0]['x0'])) if row else 0.0
                    trunc_ln = (len(old_eval) >= 4 and (len(row_eval) < 0.78 * len(old_eval)
                                                        or (old_span > 1.0 and new_span < 0.78 * old_span)))
                    if trunc_ln and (
                        ((old_has_junk or oov_old >= 6) and oov_new <= 1 and h_new >= h_old and s_new >= 82.0)
                        or (not crisp_page and oov_old >= 8 and oov_new <= oov_old - 4
                            and h_new >= h_old + 3 and s_new >= 88.0 and not new_has_stray_lead)
                        or (len(row_eval) >= len(old_eval) and (old_has_junk or s_old < 55.0)
                            and h_new >= h_old + 3 and oov_new <= oov_old and s_new >= 92.0)
                    ):
                        trunc_ln = False
                    avg_f_new = float(sum(np.log1p(known.get(w, 0)) for w in words_new if w)) / max(1, len(words_new))
                    avg_f_old = float(sum(np.log1p(known.get(w, 0)) for w in words_old if w)) / max(1, len(words_old))
                    ln_freq_win = (
                        not crisp_page and oov_new == 0 and oov_old == 0 and words_new != words_old
                        and len(words_new) <= len(words_old) and len(row_eval) == len(old_eval)
                        and has_real_word and min_s_new >= 84.0 and s_new >= 93.0
                        and avg_f_new >= avg_f_old + 1.2 and h_new >= h_old - 1
                        and (s_new >= s_old + 4.0 or min_s_old < 72.0)
                    )
                    ln_clean_override = (
                        oov_new == 0 and min_s_new >= 90.0 and s_new >= 96.0 and has_real_word
                        and h_new >= h_old - (0 if crisp_page else 1)
                        and len(row_eval) >= len(old_eval) - (1 if (not crisp_page and old_has_stray_lead and not new_has_stray_lead) else 0)
                        and (
                            (not crisp_page and (
                                (old_bad_hyph and not new_bad_hyph)
                                or (old_has_stray_lead and not new_has_stray_lead)
                                or (min_s_old < 60.0 and s_old < 91.0)
                                or (s_old < 88.0 and s_new >= s_old + 7.0)
                            ))
                            or (min_s_new >= 94.0 and s_new >= 97.0 and bool(words_new) and bool(words_old)
                                and words_new[-1] in heads_ln and words_old[-1] != words_new[-1]
                                and float(old_eval[-1].get('sure', 100.0)) < (45.0 if crisp_page else 75.0))
                        )
                    )
                    if not old_crisp and not drops_syl and not trunc_ln and (
                        ln_clean_override
                        or ln_freq_win
                        or (old_has_stray_lead and not new_has_stray_lead and oov_new <= oov_old
                            and s_new >= 93.0 and h_new >= h_old - 1 and has_real_word)
                        or (h_new >= h_old + 2 and oov_new <= oov_old)
                        or (oov_new <= oov_old - 2 and h_new >= h_old - 1 and has_real_word)
                        or (old_has_junk and oov_new < oov_old and h_new >= h_old and has_real_word)
                        or (old_has_junk and not _has_tess_junk(row_eval) and s_old < 94.0 and s_new >= 94.0 and oov_new <= oov_old
                            and h_new >= h_old - 2 and has_real_word)
                        or (old_open_bad and s_old < 84.0 and s_new >= 94.0 and oov_new <= oov_old
                            and h_new >= h_old - 2 and has_real_word)
                        or (s_old < 55.0 and s_new >= 95.0 and h_new >= h_old + 4 and has_real_word)
                        or ((h_new - 2 * oov_new) >= (h_old - 2 * oov_old) + 3 and oov_new < oov_old and h_new >= h_old and has_real_word)
                        or (s_old < 68.0 and s_new >= s_old + 18.0 and s_new >= 84.0
                            and oov_new <= oov_old - 2 and h_new >= 0.90 * h_old and has_real_word)
                        or (s_old < 68.0 and s_new >= 95.0 and s_new >= s_old + 22.0
                            and oov_new <= oov_old and h_new >= h_old - 2 and has_real_word)
                        or (s_old < 76.0 and s_new >= 96.0 and s_new >= s_old + 20.0
                            and oov_new <= oov_old and (h_new >= h_old or (oov_new == 0 and h_new >= h_old - 1)) and has_real_word)
                        or (oov_new == 0 and oov_old >= 1 and h_new >= h_old and s_new >= 82.0)
                        or (oov_old >= 1 and oov_new <= oov_old and h_new >= h_old and s_new >= s_old + 12.0 and s_new >= 85.0 and has_real_word)
                        or (oov_new == 0 and s_old < 68.0 and s_new >= s_old + 18.0 and s_new >= 88.0
                            and h_new >= h_old + 2 and has_real_word)
                        or (h_old <= 2 and oov_old >= 4 and s_old < 72.0 and s_new >= 93.0
                            and s_new >= s_old + 15.0 and t_new >= 5)
                        or (s_old < 72.0 and min_s_old < 40.0 and s_new >= 94.0 and oov_new <= 1
                            and h_new >= h_old - 2 and has_real_word)
                        or (old_bad_hyph and not new_bad_hyph and oov_new == 0 and h_new >= h_old
                            and s_new >= 90.0 and s_new >= s_old + 12.0)
                    ):
                        force_ln = True
                    else:
                        if not old_crisp and row and has_real_word:
                            rows.append(row)
                        continue
            elif best is None or best[1] < 0:
                if _alpha_len(row) >= 4 and _row_sure(row) >= 75.0:
                    force_ln = True
            else:
                def _is_garbled_tok2(t_s: str) -> bool:
                    if any(ch in '@#$%^&*=+<>~\\{}/|“”' for ch in t_s):
                        return True
                    if any(ch.isdigit() for ch in t_s) and any(ch.isalpha() for ch in t_s):
                        return True
                    if any(a.islower() and b.isupper() for a, b in zip(t_s, t_s[1:])) \
                            or any(a.isupper() and b.isupper() and c.islower() for a, b, c in zip(t_s, t_s[1:], t_s[2:])):
                        return True
                    return False
                junk_old = sum(1 for s in best[0] if _is_garbled_tok2(s.get('text', '')))
                junk_new = sum(1 for s in row if _is_garbled_tok2(s.get('text', '')))
                join_old = sum(1 for s in best[0] if s.get('join'))
                join_new = sum(1 for s in row if s.get('join'))
                s_old_ne, s_new_ne = _row_sure(best[0]), _row_sure(row)
                a_old_ne = ''.join(_fold_alpha(s.get('text', '')) for s in best[0])
                a_new_ne = ''.join(_fold_alpha(s.get('text', '')) for s in row)
                sim_ne = (len(a_old_ne) > 0 and len(a_new_ne) > 0
                          and abs(len(a_old_ne) - len(a_new_ne)) <= max(3, int(0.15 * len(a_old_ne)))
                          and _edit_dist(a_old_ne, a_new_ne, max(4, int(0.25 * len(a_old_ne)))) <= max(3, int(0.20 * len(a_old_ne))))
                min_old_ne = min((float(s.get('sure', 100.0)) for s in best[0]), default=100.0)
                min_new_ne = min((float(s.get('sure', 0.0)) for s in row), default=0.0)
                sim_ne_expand = (
                    s_new_ne >= 92.0 and min_new_ne >= 75.0 and len(row) > len(best[0])
                    and len(a_old_ne) > 0 and len(a_new_ne) > len(a_old_ne)
                    and abs(len(a_old_ne) - len(a_new_ne)) <= max(6, int(0.28 * len(a_old_ne)))
                    and _edit_dist(a_old_ne, a_new_ne, max(7, int(0.32 * len(a_old_ne)))) <= max(6, int(0.30 * len(a_old_ne)))
                )
                if ((junk_old >= 1 and junk_new < junk_old)
                        or (s_old_ne < 62.0 and s_new_ne >= s_old_ne + 12.0)
                        or (s_old_ne < 72.0 and join_new > join_old and s_new_ne >= 80.0 and sim_ne)
                        or (min_old_ne < 55.0 and min_new_ne >= 68.0 and s_new_ne >= 85.0 and len(row) >= len(best[0]) and sim_ne)
                        or (min_old_ne < 60.0 and s_old_ne < 86.0 and s_new_ne >= 92.0 and len(row) >= len(best[0]) and sim_ne)
                        or (s_old_ne < 84.0 and sim_ne_expand)
                        or (s_old_ne < 78.0 and s_new_ne >= 90.0 and len(row) >= len(best[0]) and sim_ne)) \
                        and s_new_ne >= 78.0 and _alpha_len(row) >= 0.60 * _alpha_len(best[0]):
                    force_ln = True
            if force_ln:
                if best is not None and best[1] >= 0:
                    _keep_lyric_case(row, read(HIGH))
                best = (row, max(fit, best[1] + 0.01) if best is not None else fit)
                rows.append(row)
            elif not band.get('non_eng') and row and _row_sure(row) >= 85.0:
                rows.append(row)
            continue
        elif -ENH_LYRICNET < size <= -ENH_NOMUSIC:
            # Music-masked or deskewed handwritten fallback: rescue dropped rows (>=4 held lexicon letters + >=1 real word)
            # or strictly improve held lexicon letters without adding OOV noise.
            if fit < 0:
                continue
            force_hw = False
            if known:
                row_eval = _mend_hyphenated([dict(s) for s in row], known, ways, band.get('carried', '')) if (mend and ways) else row
                if ONE and ways and mend:
                    row_eval = _whole(row_eval, known, ways, bar_xs=band.get('bar_xs'))
                h_new, t_new = _held(row_eval, known)
                words_new = [''.join(ch for p in w for ch in p['text'].lower() if ch.isalpha()) for w in _read_words(row_eval)]
                has_real_word = any(len(w) >= 2 and w in known for w in words_new)
                if best is None or best[1] < 0:
                    if h_new < 4 or not has_real_word:
                        continue
                    force_hw = True
                else:
                    old_eval = _mend_hyphenated([dict(s) for s in best[0]], known, ways, band.get('carried', '')) if (mend and ways) else best[0]
                    if ONE and ways and mend:
                        old_eval = _whole(old_eval, known, ways, bar_xs=band.get('bar_xs'))
                    h_old, t_old = _held(old_eval, known)
                    if h_new >= h_old + 2 and (t_new - h_new) <= (t_old - h_old):
                        force_hw = True
                    else:
                        if row and has_real_word:
                            rows.append(row)
                        continue
            if force_hw:
                best = (row, max(fit, best[1] + 0.01) if best is not None else fit)
                rows.append(row)
                continue
        elif -FEW_SIZE <= size <= -ENH_STRETCH:
            # Horizontal stretch pass is only for rescuing genuine condensed-font OOV failures on accepted lyric rows:
            # never resurrect rejected dynamic/noise bands, require >= 2 extra held lexicon letters, and never add OOV noise.
            if best is None or best[1] < 0:
                continue
            if known:
                h_new, t_new = _held(row, known)
                h_old, t_old = _held(best[0], known)
                if h_new < h_old + 2 or (t_new - h_new) > (t_old - h_old):
                    continue
        if not again:
            firsts |= lacking
            firm = lacking if firm is None else firm & lacking
        rows.append(row)
        if -ENH_NOMUSIC < size <= -ENH_CHUNK and row:
            chunk_rows.append(row)
        if ((again and CROSS_LIST and not mend) or (not known and band.get('non_eng') and size > -ENH_STRETCH)) \
                and best is not None and best[1] >= 0 \
                and not (known and _held(row, known)[0] > _held(best[0], known)[0]):
            is_nocross = -ENH_CLAHE < size < 0
            is_non_eng_chunk = bool(band.get('non_eng')) and (-ENH_NOMUSIC < size <= -ENH_CHUNK)
            b_sp_c = float(band['x1'] - band['x0'])
            sp_px_c = max(1.0, float(band.get('space', 20.0)))
            old_sp_c = (float(best[0][-1]['x1']) - float(best[0][0]['x0'])) if best[0] else 0.0
            new_sp_c = (float(row[-1]['x1']) - float(row[0]['x0'])) if row else 0.0
            rescues_span = (
                is_non_eng_chunk and b_sp_c > 6.0 * sp_px_c
                and old_sp_c < 0.42 * b_sp_c and new_sp_c >= old_sp_c + 2.5 * sp_px_c
                and _alpha_len(row) >= _alpha_len(best[0]) + 3
                and _row_sure(row) >= 18.0
            )
            rescues_ara = (
                is_non_eng_chunk and band.get('band_lang') == 'ara' and bool(row)
                and (_ara_row_quality(row) >= _ara_row_quality(best[0]))
            )
            def _bar_punct_cnt(eval_r: list[dict]) -> int:
                return sum(
                    1 for s in eval_r
                    if any(c in '|[]{}' for c in s.get('text', ''))
                    or ('/' in s.get('text', '') and any(ch.isalpha() for ch in s.get('text', '')))
                )
            def _non_eng_lit_chars(eval_r: list[dict], lg_c: str) -> int:
                if lg_c not in ('rus', 'chu', 'grc', 'ell', 'ara'):
                    return 0
                vmap_c, _ = _liturgical_index(lg_c)
                if not vmap_c:
                    return 0
                lkey_c = 'ara' if lg_c == 'ara' else ('grc' if lg_c in ('grc', 'ell') else 'rus')
                tot_l = 0
                for wp in _read_words(eval_r):
                    w_str = ''.join(p.get('text', '') for p in wp)
                    sk_c = _non_eng_skeleton(w_str, lkey_c)
                    if sk_c in vmap_c or (lkey_c == 'rus' and sk_c.endswith('ь') and sk_c[:-1] in vmap_c):
                        tot_l += len(sk_c)
                return tot_l
            b_lg_p = str(band.get('band_lang') or '')
            old_bp, new_bp = _bar_punct_cnt(best[0]), _bar_punct_cnt(row)
            rescues_barline = (
                old_bp > 0 and new_bp < old_bp
                and _alpha_len(row) >= 0.85 * _alpha_len(best[0])
                and _row_sure(row) >= 60.0
            )
            rescues_missing_ne = (
                bool(band.get('non_eng')) and not band.get('few')
                and (
                    (_alpha_len(row) >= _alpha_len(best[0]) + 4 and _row_sure(row) >= 58.0)
                    or (len(row) > len(best[0]) and _alpha_len(row) >= _alpha_len(best[0]) + 1 and _row_sure(row) >= 65.0)
                )
                and _non_eng_lit_chars(row, b_lg_p) >= _non_eng_lit_chars(best[0], b_lg_p)
                and new_bp <= old_bp
            )
            rescues_lit_ne = (
                bool(band.get('non_eng')) and not band.get('few') and b_lg_p in ('rus', 'chu', 'grc', 'ell')
                and _non_eng_lit_chars(row, b_lg_p) > _non_eng_lit_chars(best[0], b_lg_p) + 2
                and _alpha_len(row) >= 0.90 * _alpha_len(best[0])
                and _row_sure(row) >= 58.0 and new_bp <= old_bp
            )
            allow_no_lex = (
                not known and ROW is not None and (
                    (_alpha_len(row) >= 0.80 * _alpha_len(best[0])
                     and (
                         fit > best[1] if not again
                         else (best[1] < ROW <= fit or (is_nocross and fit >= best[1] + 4.0))
                     ))
                    or rescues_span
                    or rescues_ara
                    or rescues_barline
                    or rescues_missing_ne
                    or rescues_lit_ne
                )
            )
            if (rescues_span or rescues_ara or rescues_barline or rescues_missing_ne or rescues_lit_ne) and fit <= best[1]:
                fit = best[1] + 0.01
            best_sure = _row_sure(best[0])
            best_noisy = best_sure < 65.0 or any(any(c in '|[]{}' for c in s.get('text', '')) for s in best[0])
            allow_non_eng = (bool(known) and is_nocross and best_noisy
                             and _held(row, known)[0] >= _held(best[0], known)[0]
                             and _alpha_len(row) >= 0.80 * _alpha_len(best[0])
                             and _row_sure(row) >= best_sure + 6.0)
            if not (allow_no_lex or allow_non_eng):
                continue
        if second and known and SECOND_MORE and best is not None and best[1] >= 0:
            (held, total), (old, before) = _held(row, known, SECOND_MORE), _held(best[0], known, SECOND_MORE)
            if not (total - held < before - old and held >= old):
                continue
            if SECOND_FIRM and firm and firm - lacking and total < before:
                continue
        if best is None or fit > best[1]:
            best = (row, fit)
        if whole and band.get('few') and any(s.get('sure', 0.0) < 25.0 for s in row):
            whole = False        # a zero-confidence slur-merged token on a sparse row is not whole
        if whole and not again and known and mend and _unread(read(size), grey, band):
            whole = False        # a letter of the row stands in no word of this reading: the other sizes are read
        if whole and not (
            band.get('band_lang') == 'ara'
            and size > -ENH_CHUNK
            and any(-ENH_NOMUSIC < s <= -ENH_CHUNK for s in more)
        ):
            if known and mend and any(s <= -ENH_LYRICNET for s in more) and (
                _has_tess_junk(row)
                or (_row_sure(row) < 80.0 or any(s.get('sure', 0.0) < 50.0 for s in row))
                or (not crisp_page and (_row_sure(row) < 90.0 or any(s.get('sure', 0.0) < 65.0 for s in row)
                                        or _has_leading_stray_1let(row) or _has_bad_hyph(row)))
            ):
                only_ln = True
                continue
            break
    row = best[0] if best else []
    if not known and len(rows) > 1 and row:
        b_lg = str(band.get('band_lang') or '')
        others_ne = [other for other in rows if other is not row and other]
        if others_ne and (band.get('non_eng') or b_lg == 'eng'):
            row = [dict(s) for s in row]
            for idx_s, s_tok in enumerate(row):
                s_su = float(s_tok.get('sure', 0.0))
                s_al_cur = _fold_alpha(s_tok.get('text', ''))
                sx0, sx1 = float(s_tok['x0']), float(s_tok['x1'])
                sw = max(1.0, sx1 - sx0)
                if not band.get('non_eng') and len(s_al_cur) == 2 and len(others_ne) >= 2:
                    # Multi-pass high-conf consensus overrides a lone LyricNet 2-letter glitch (e.g. `'il'` vs `3x 'iz'`).
                    cons_2: dict[str, list[tuple[str, float]]] = {}
                    saw_cur_2 = False
                    for other_r in others_ne:
                        hits_2 = [
                            c for c in other_r
                            if (min(sx1, float(c['x1'])) - max(sx0, float(c['x0'])))
                            > 0.50 * min(sw, max(1.0, float(c['x1']) - float(c['x0'])))
                        ]
                        if len(hits_2) != 1:
                            continue
                        c2 = hits_2[0]
                        ca2 = _fold_alpha(c2.get('text', ''))
                        if ca2 == s_al_cur:
                            saw_cur_2 = True
                        elif len(ca2) == 2 and float(c2.get('sure', 0.0)) >= 92.0 \
                                and scripts.count_lang_script_letters(b_lg, c2.get('text', ''))[1] == 0:
                            cons_2.setdefault(ca2, []).append((c2.get('text', ''), float(c2.get('sure', 0.0))))
                    if not saw_cur_2 and len(cons_2) == 1:
                        only_hits = next(iter(cons_2.values()))
                        if len(only_hits) >= 2:
                            best_t2, best_s2 = max(only_hits, key=lambda kv: kv[1])
                            row[idx_s]['text'] = best_t2
                            row[idx_s]['sure'] = best_s2
                            continue
                if s_su >= (40.0 if band.get('non_eng') else 90.0):
                    continue
                if b_lg == 'ara' and (
                    bool(s_tok.get('join'))
                    or (idx_s > 0 and bool(row[idx_s - 1].get('join')))
                    or _ara_skeleton(s_tok.get('text', '')) in _liturgical_index('ara')[0]
                ):
                    continue
                best_cand_txt: str | None = None
                best_cand_su = max(48.0, s_su + 18.0) if band.get('non_eng') else (
                    max(72.0, s_su + 6.0) if s_su < 75.0 else max(90.0, s_su + 2.0)
                )
                for other_r in others_ne:
                    hits_c = [
                        c for c in other_r
                        if (min(sx1, float(c['x1'])) - max(sx0, float(c['x0'])))
                        > 0.50 * min(sw, max(1.0, float(c['x1']) - float(c['x0'])))
                    ]
                    if len(hits_c) != 1:
                        continue
                    cand = hits_c[0]
                    c_su = float(cand.get('sure', 0.0))
                    ca_f = _fold_alpha(cand.get('text', ''))
                    ext_prefix = (not band.get('non_eng') and s_su < 85.0 and c_su >= 72.0
                                  and len(ca_f) > len(s_al_cur) >= 2 and ca_f.startswith(s_al_cur))
                    if c_su < best_cand_su and not ext_prefix:
                        continue
                    cx0, cx1 = float(cand['x0']), float(cand['x1'])
                    cw = max(1.0, cx1 - cx0)
                    rev_hits = sum(
                        1 for r_t in row
                        if (min(float(r_t['x1']), cx1) - max(float(r_t['x0']), cx0))
                        > 0.30 * min(max(1.0, float(r_t['x1']) - float(r_t['x0'])), cw)
                    )
                    if rev_hits != 1:
                        continue
                    ctxt = cand.get('text', '')
                    if not ctxt or any(ch.isdigit() or ch in '@#$%^&*=+<>~\\{}/[]|"\'“”‘’' for ch in ctxt):
                        continue
                    if not band.get('non_eng'):
                        lets_c = [ch for ch in ctxt if ch.isalpha()]
                        if not lets_c or any(a.islower() and b.isupper() for a, b in zip(lets_c, lets_c[1:])) \
                                or any(a.isupper() and b.isupper() and c2.islower() for a, b, c2 in zip(lets_c, lets_c[1:], lets_c[2:])):
                            continue
                    nat_c, for_c = scripts.count_lang_script_letters(b_lg, ctxt) if b_lg else (
                        sum(scripts.is_lyric_letter(ch) for ch in ctxt), 0
                    )
                    if nat_c < 1 or for_c > 0:
                        continue
                    if band.get('non_eng') and sum(scripts.is_lyric_letter(ch) for ch in ctxt) < sum(scripts.is_lyric_letter(ch) for ch in s_tok.get('text', '')):
                        continue
                    best_cand_txt = ctxt
                    best_cand_su = c_su
                if best_cand_txt is not None:
                    row[idx_s]['text'] = best_cand_txt
                    row[idx_s]['sure'] = best_cand_su
            if band.get('non_eng') and not band.get('few') and chunk_rows and b_lg != 'ara':
                sp_px_g = max(1.0, float(band.get('space') or 20.0))
                vmap_g, _ = _liturgical_index(b_lg)
                lkey_g = 'grc' if b_lg in ('grc', 'ell') else ('rus' if b_lg in ('rus', 'chu', 'ukr', 'bul', 'srp') else '')
                for ch_r in chunk_rows:
                    for c_tok in ch_r:
                        c_su = float(c_tok.get('sure', 0.0))
                        ctxt = c_tok.get('text', '')
                        if c_su < 75.0 or not ctxt:
                            continue
                        if any(ch.isdigit() or ch in '@#$%^&*=+<>~\\{}/[]|"\'“”‘’' for ch in ctxt):
                            continue
                        nat_c, for_c = scripts.count_lang_script_letters(b_lg, ctxt) if b_lg else (
                            sum(scripts.is_lyric_letter(ch) for ch in ctxt), 0
                        )
                        alpha_c = ''.join(ch.lower() for ch in ctxt if scripts.is_lyric_letter(ch))
                        if nat_c < 1 or for_c > 0 or not scripts.has_vowel_or_abjad(alpha_c):
                            continue
                        cx0, cx1 = float(c_tok['x0']), float(c_tok['x1'])
                        cw = max(1.0, cx1 - cx0)
                        overlaps_row = [
                            idx_r for idx_r, r_t in enumerate(row)
                            if (min(float(r_t['x1']), cx1) - max(float(r_t['x0']), cx0))
                            > 0.20 * min(max(1.0, float(r_t['x1']) - float(r_t['x0'])), cw)
                        ]
                        if overlaps_row:
                            continue
                        ins_i = 0
                        while ins_i < len(row) and float(row[ins_i]['x0']) < cx0:
                            ins_i += 1
                        # Case A: stray low-conf melisma artifact in same slot that -ENH_CHUNK scrubbed while reading the true syllable
                        replaced_mel = False
                        for adj_i in (ins_i - 1, ins_i):
                            if 0 <= adj_i < len(row) and float(row[adj_i].get('sure', 0.0)) < 40.0:
                                ax0, ax1 = float(row[adj_i]['x0']), float(row[adj_i]['x1'])
                                aw = max(1.0, ax1 - ax0)
                                adj_in_ch = any(
                                    (min(float(ct['x1']), ax1) - max(float(ct['x0']), ax0))
                                    > 0.25 * min(max(1.0, float(ct['x1']) - float(ct['x0'])), aw)
                                    for ct in ch_r
                                )
                                if not adj_in_ch:
                                    row[adj_i] = dict(c_tok)
                                    replaced_mel = True
                                    break
                        if replaced_mel:
                            continue
                        # Case B: empty horizontal gap where full-band Tesseract dropped a syllable
                        gap_l = (cx0 - float(row[ins_i - 1]['x1'])) if ins_i > 0 else 1e9
                        gap_r = (float(row[ins_i]['x0']) - cx1) if ins_i < len(row) else 1e9
                        need_gap = (0.8 * sp_px_g) if (0 < ins_i < len(row)) else (1.5 * sp_px_g)
                        prev_joined = ins_i > 0 and bool(row[ins_i - 1].get('join'))
                        hits_lit = False
                        if vmap_g and lkey_g:
                            cand_w = alpha_c
                            if prev_joined:
                                cand_w = ''.join(ch.lower() for ch in row[ins_i - 1].get('text', '') if scripts.is_lyric_letter(ch)) + cand_w
                            if c_tok.get('join') and ins_i < len(row):
                                cand_w = cand_w + ''.join(ch.lower() for ch in row[ins_i].get('text', '') if scripts.is_lyric_letter(ch))
                            hits_lit = _non_eng_skeleton(cand_w, lkey_g) in vmap_g
                        if gap_l >= need_gap and gap_r >= need_gap and (prev_joined or hits_lit or c_su >= 82.0):
                            row.insert(ins_i, dict(c_tok))
                if b_lg in ('grc', 'ell'):
                    # Drop isolated low-conf short melisma specks (<55 for 1-char, <45 for 2-char) absent from all -ENH_CHUNK readings.
                    kept_grc_ch: list[dict] = []
                    for r_t in row:
                        r_su = float(r_t.get('sure', 0.0))
                        r_al = ''.join(ch for ch in r_t.get('text', '') if scripts.is_lyric_letter(ch))
                        max_su_drop = 55.0 if len(r_al) == 1 else 45.0
                        if r_su < max_su_drop and 1 <= len(r_al) <= 2 and not r_t.get('join'):
                            rx0, rx1 = float(r_t['x0']), float(r_t['x1'])
                            rw = max(1.0, rx1 - rx0)
                            in_ch = any(
                                (min(float(ct['x1']), rx1) - max(float(ct['x0']), rx0))
                                > 0.20 * min(max(1.0, float(ct['x1']) - float(ct['x0'])), rw)
                                for ch_r in chunk_rows for ct in ch_r
                            )
                            if not in_ch:
                                continue
                        kept_grc_ch.append(r_t)
                    row = kept_grc_ch
    if MEND_BEFORE and known and mend and band.get('carried') and len(rows) > 1:
        row = _other_before(row, [other for other in rows if other is not row], known, band['carried'])
    if OTHER_SIZE and known and mend and len(rows) > 1:
        row = _other_size(row, [other for other in rows if other is not row], known)
    if PAIR_OTHER and known and mend and len(rows) > 1 and getattr(known, 'pairs', None):
        row = _other_pair(row, [other for other in rows if other is not row], known)
    if known and mend and len(rows) > 1:
        row = _recover_gap_words(row, [other for other in rows if other is not row], known, band)
        if PAIR_OTHER and getattr(known, 'pairs', None):
            row = _other_pair(row, [other for other in rows if other is not row], known)
    if PAIR and known and mend and getattr(known, 'pairs', None):
        row = _between(row, known, [other for other in rows if other is not row])
        row = _mend_trigram(row, known, band=band)
    if known and mend and ways:
        row = _mend_hyphenated(row, known, ways, carried=band.get('carried', ''))
    if PAIR and known and mend and getattr(known, 'pairs', None):
        row = _mend_trigram(row, known, band=band)
    if MEND_WAY and known and mend and ways and getattr(known, 'pairs', None):
        row = _by_way(row, known, ways)
    if SMALL_I and known and mend:
        # After the reading is chosen: a stray word that goes must not change which reading is kept (see CLEF).
        row = [syllable for number, syllable in enumerate(row)
               if syllable['join'] or (number and row[number - 1]['join']) or syllable['text'].strip(STOPS + '\'"‘’“”') != 'i']
    if known and mend:
        row = _prune_stray_letters(row, known)
    if ONE and ways and mend:
        row = _whole(row, known, ways, bar_xs=band.get('bar_xs'))
        # Drop trailing extender-underline duplicate of a sentence-final word (e.g. 'Judge.' + wide 'Judge.(40.8)').
        if len(row) >= 2 and not row[-1].get('join') and not row[-2].get('join'):
            bh_j = max(1.0, float(band['bottom'] - band['top']))
            w_prev = ''.join(c for c in row[-2].get('text', '').lower() if c.isalpha())
            w_last = ''.join(c for c in row[-1].get('text', '').lower() if c.isalpha())
            w_span = float(row[-1]['x1']) - float(row[-1]['x0'])
            if w_last and w_last == w_prev and row[-2].get('text', '').rstrip().endswith('.') \
                    and w_span > 8.0 * bh_j and float(row[-1].get('sure', 0.0)) < 55.0:
                row = row[:-1]
    if not known and band.get('non_eng') and row:
        row = _repair_non_eng_row(row, str(band.get('band_lang') or ''), carried=str(band.get('carried') or ''))
    if ways:
        row = _parted(row, ways)
        # Preserve an explicit printed 2-syllable hyphenation attested at high confidence in another pass
        # when `_parted` guessed a different split from an unhyphenated pass (`cut=True`, e.g. `tram-pling` vs `tramp-ling`).
        if known and mend and len(rows) > 1 and row:
            for idx_p in range(len(row) - 1):
                p0, p1 = row[idx_p], row[idx_p + 1]
                if not p0.get('join') or p1.get('join') or not p1.get('cut'):
                    continue
                a0 = ''.join(c for c in p0.get('text', '').lower() if c.isalpha())
                a1 = ''.join(c for c in p1.get('text', '').lower() if c.isalpha())
                whole_p = a0 + a1
                if whole_p not in ways or len(ways[whole_p]) != 2:
                    continue
                attested: tuple[str, str] | None = None
                for other_r in rows:
                    if other_r is row:
                        continue
                    for oi in range(len(other_r) - 1):
                        q0, q1 = other_r[oi], other_r[oi + 1]
                        if not q0.get('join') or q1.get('join') or q1.get('cut'):
                            continue
                        if float(q0.get('sure', 0.0)) < 78.0 or float(q1.get('sure', 0.0)) < 78.0:
                            continue
                        qa0 = ''.join(c for c in q0.get('text', '').lower() if c.isalpha())
                        qa1 = ''.join(c for c in q1.get('text', '').lower() if c.isalpha())
                        if qa0 + qa1 == whole_p and (qa0, qa1) != (a0, a1):
                            attested = (qa0, qa1)
                            break
                    if attested is not None:
                        break
                if attested is not None:
                    full_txt = p0.get('text', '') + p1.get('text', '')
                    lets_tot = sum(c.isalpha() for c in full_txt)
                    if lets_tot == len(whole_p) and len(attested[0]) > 0:
                        split_at = 0
                        seen_l = 0
                        for ci_s, ch_s in enumerate(full_txt):
                            seen_l += ch_s.isalpha()
                            if seen_l == len(attested[0]):
                                split_at = ci_s + 1
                                break
                        if 0 < split_at < len(full_txt):
                            xm_p = float(p0['x0']) + (float(p1['x1']) - float(p0['x0'])) * (split_at / len(full_txt))
                            row[idx_p] = dict(p0, text=full_txt[:split_at], x1=xm_p, join=True)
                            row[idx_p + 1] = dict(p1, text=full_txt[split_at:], x0=xm_p, join=p1.get('join', False))
                            row[idx_p + 1].pop('cut', None)
    return row


def _repair_non_eng_row(row: list[dict], band_lang: str, carried: str = '') -> list[dict]:
    """Post-OCR split + Slavonic/Cyrillic orthographic repair on finalized non-English syllable rows."""
    code = scripts.LANGUAGE_ALIASES.get(band_lang.lower(), band_lang.lower())
    if code not in ('rus', 'chu', 'grc', 'ell') or not row:
        return row
    lkey = 'grc' if code in ('grc', 'ell') else 'rus'
    vmap, by_len = _liturgical_index(code)
    out = [dict(s) for s in row]

    # 0. Split broken degraded double-dot hyphens inside syllables ('скре..се' -> 'скре-' 'се')
    dd_out: list[dict] = []
    for s in out:
        ts = s.get('text', '')
        if '..' in ts and any(scripts.is_lyric_letter(c) for c in ts):
            m_dd = re.match(r'^([^\W\d_]{2,})\.\.([^\W\d_]{2,}[.,;:!?]*)$', ts, flags=re.UNICODE)
            if m_dd and scripts.has_vowel_or_abjad(m_dd.group(1)) and scripts.has_vowel_or_abjad(m_dd.group(2)):
                x0_s, x1_s = float(s['x0']), float(s['x1'])
                xm = x0_s + (x1_s - x0_s) * (len(m_dd.group(1)) / max(1, len(ts) - 2))
                dd_out.append(dict(s, text=m_dd.group(1), x1=xm - 0.5, join=True))
                dd_out.append(dict(s, text=m_dd.group(2), x0=xm + 0.5))
                continue
        dd_out.append(s)
    out = dd_out

    # 1. Split merged syllable+word tails (e.g. 'су-' + 'щимво' -> 'су-щим' 'во')
    if vmap:
        split_out: list[dict] = []
        prefix_a = ''
        for s in out:
            t_s = s.get('text', '')
            punct_c = STOPS + '\'"‘’“”()[]'
            i0 = 0
            while i0 < len(t_s) and t_s[i0] in punct_c:
                i0 += 1
            i1 = len(t_s)
            while i1 > i0 and t_s[i1 - 1] in punct_c:
                i1 -= 1
            lead_p, core_p, trail_p = t_s[:i0], t_s[i0:i1], t_s[i1:]
            chars = list(unicodedata.normalize('NFC', core_p))
            full_sk = _non_eng_skeleton(prefix_a + core_p, lkey)
            did_sp = False
            if len(chars) >= 5 and full_sk not in vmap:
                for ci in range(2, len(chars) - 1):
                    l_raw, r_raw = ''.join(chars[:ci]), ''.join(chars[ci:])
                    l_full_sk = _non_eng_skeleton(prefix_a + l_raw, lkey)
                    r_sk = _non_eng_skeleton(r_raw, lkey)
                    if not l_full_sk or not r_sk:
                        continue
                    both_long = (len(l_full_sk) >= 3 and len(r_sk) >= 3)
                    short_ok = (len(l_full_sk) >= 3 and r_sk in _NE_SHORT_WORDS) or (l_full_sk in _NE_SHORT_WORDS and len(r_sk) >= 3)
                    l_ok = l_full_sk in vmap or (lkey == 'rus' and l_raw.lower().endswith(('ъ', 'ь')) and len(l_full_sk) >= 3 and l_full_sk[:-1] in vmap)
                    if (both_long or short_ok) and l_ok and r_sk in vmap:
                        x0_s, x1_s = float(s['x0']), float(s['x1'])
                        xm = x0_s + (x1_s - x0_s) * (ci / max(1, len(chars)))
                        s1 = dict(s, text=lead_p + l_raw, x1=xm - 0.5, join=False)
                        s2 = dict(s, text=r_raw + trail_p, x0=xm + 0.5)
                        split_out.extend((s1, s2))
                        prefix_a = ''
                        did_sp = True
                        break
            if not did_sp:
                split_out.append(s)
                prefix_a = (prefix_a + core_p) if s.get('join') else ''
        out = split_out

    if lkey == 'grc':
        # Drop neume/glyph gibberish (medial final-sigma 'ς', >=2 lower->upper transitions, stray non-Greek ASCII,
        # or standalone vowelless ALL-CAPS OOV junk like 'ΜΝ'), and fix duplicate accented vowel ('ὺυ' -> 'ὺ').
        cleaned_grc: list[dict] = []
        for s in out:
            tg = s.get('text', '')
            nat_g, for_g = scripts.count_lang_script_letters('grc', tg)
            if for_g > 0 and nat_g == 0:
                continue
            lets_g = [c for c in tg if scripts._is_greek_char(c)]
            if len(lets_g) >= 2 and all(c.isupper() for c in lets_g) and not scripts.has_vowel_or_abjad(tg):
                if _non_eng_skeleton(tg, 'grc') not in vmap:
                    continue
            if len(lets_g) >= 5:
                trans_lu = sum(1 for a, b in zip(lets_g, lets_g[1:]) if a.islower() and b.isupper())
                has_med_s = any(a == 'ς' and b.isalpha() for a, b in zip(tg, tg[1:]))
                if trans_lu >= 2 or has_med_s:
                    continue
            for v_acc, v_plain in (('ὰ', 'α'), ('ά', 'α'), ('ὲ', 'ε'), ('έ', 'ε'), ('ὴ', 'η'), ('ή', 'η'),
                                   ('ὶ', 'ι'), ('ί', 'ι'), ('ὸ', 'ο'), ('ό', 'ο'), ('ὺ', 'υ'), ('ύ', 'υ'), ('ὼ', 'ω'), ('ώ', 'ω')):
                if (v_acc + v_plain) in tg:
                    tg = tg.replace(v_acc + v_plain, v_acc)
            s = dict(s, text=tg)
            cleaned_grc.append(s)
        # Conservative Greek liturgical repair (unique 1-edit or same-length 2-edit for >=6-char OOV words like `θαγάζῳ` -> `θανάτῳ`).
        if vmap:
            carried_g = _non_eng_skeleton(carried, 'grc') if carried else ''
            words_g = _read_words(cleaned_grc)
            for idx_g, wg in enumerate(words_g):
                wg_cores = [p.get('text', '').strip(STOPS + '\'"‘’“”()[]') for p in wg]
                full_g = ''.join(wg_cores)
                sk_g = _non_eng_skeleton(full_g, 'grc')
                if len(sk_g) < 4 or sk_g in vmap:
                    continue
                n_g = len(sk_g)
                hits_g: list[str] = []
                used_carried_g = False
                if n_g >= 5:
                    if min(float(p.get('sure', 0.0)) for p in wg) < 94.0 or len(wg) == 1:
                        hits_g = [ck_g for ck_g in by_len.get(n_g, ()) if _edit_dist(sk_g, ck_g, 1) == 1]
                        if len(hits_g) != 1 and min(float(p.get('sure', 0.0)) for p in wg) < 85.0:
                            hits_g = []
                            for ln_g in (n_g, n_g + 1, n_g - 1):
                                if ln_g < 5:
                                    continue
                                for ck_g in by_len.get(ln_g, ()):
                                    if _edit_dist(sk_g, ck_g, 1) == 1:
                                        hits_g.append(ck_g)
                        if len(hits_g) != 1 and n_g >= 6 and min(float(p.get('sure', 0.0)) for p in wg) < 85.0:
                            hits_g = [
                                ck_g for ck_g in by_len.get(n_g, ())
                                if ck_g[0] == sk_g[0] and _edit_dist(sk_g, ck_g, 2) <= 2
                            ]
                elif idx_g == 0 and carried_g and len(carried_g) >= 2 and min(float(p.get('sure', 0.0)) for p in wg) < 80.0:
                    comb_g = carried_g + sk_g
                    if comb_g not in vmap and len(comb_g) >= 6:
                        hits_g = [
                            ck_g for ck_g in by_len.get(len(comb_g), ())
                            if ck_g.startswith(carried_g) and _edit_dist(comb_g, ck_g, 1) == 1
                        ]
                        used_carried_g = (len(hits_g) == 1)
                if len(hits_g) == 1:
                    canon_g = vmap[hits_g[0]]
                    canon_lets = list(unicodedata.normalize('NFC', canon_g))
                    if used_carried_g:
                        canon_lets = canon_lets[len(carried_g):]
                    wg_lens = [len(list(unicodedata.normalize('NFC', c))) for c in wg_cores]
                    if sum(wg_lens) == len(canon_lets) and all(l_c >= 1 for l_c in wg_lens):
                        pos_g = 0
                        for p_g, lc_g in zip(wg, wg_lens):
                            pt_g = p_g.get('text', '')
                            new_core = ''.join(canon_lets[pos_g:pos_g + lc_g])
                            pos_g += lc_g
                            if pt_g[:1].isupper() and new_core[:1].islower():
                                new_core = new_core[:1].upper() + new_core[1:]
                            m_g = re.match(r'^([^A-Za-z\u0370-\u03ff\u1f00-\u1fff]*)(.*?)([^A-Za-z\u0370-\u03ff\u1f00-\u1fff]*)$', pt_g)
                            if m_g:
                                p_g['text'] = m_g.group(1) + new_core + m_g.group(3)
        return cleaned_grc

    if lkey != 'rus' or not vmap:
        return out

    # 2. Systematic Slavonic / Old-Cyrillic orthographic repairs for `rus.traineddata`
    _cyr_cons = set('бвгджзклмнпрстфхцчшщ')
    for j_i in range(len(out) - 1):
        if not out[j_i].get('join'):
            p0_j = out[j_i].get('text', '').strip(STOPS + '\'"‘’“”()[]')
            p1_j = out[j_i + 1].get('text', '').strip(STOPS + '\'"‘’“”()[]')
            sk0_j = _non_eng_skeleton(p0_j, 'rus')
            sk1_j = _non_eng_skeleton(p1_j, 'rus')
            if 2 <= len(sk0_j) <= 3 and 1 <= len(sk1_j) <= 2 and sk0_j not in vmap and sk1_j not in vmap \
                    and sk0_j not in _NE_SHORT_WORDS and sk1_j not in _NE_SHORT_WORDS \
                    and float(out[j_i].get('sure', 0.0)) < 50.0 and float(out[j_i + 1].get('sure', 0.0)) < 65.0:
                if any(k.startswith(sk0_j) and k.endswith(sk1_j[-1:]) and len(k) >= len(sk0_j) + len(sk1_j) for k in vmap):
                    out[j_i]['join'] = True
    words = _read_words(out)
    for w_parts in words:
        w_txt = ''.join(p.get('text', '') for p in w_parts)
        if not any(scripts._is_cyrillic_char(c) for c in w_txt):
            continue
        # 2a. Mixed-case `Ъ` (per-syllable) or pre-consonant `ъ`/`Ъ` is a misread yat `ѣ`/`Ѣ` (e.g. `КрЪп`, `гробЪхь`, `вък`)
        for p in w_parts:
            pt = p.get('text', '')
            if ('$' in pt or '%' in pt) and len(pt) >= 3:
                pt = re.sub(r'(?<=[А-Яа-яЁёІі])[$%](?=[А-Яа-яЁёІі])', 'ѣ', pt)
                p['text'] = pt
            if 'ъ' not in pt and 'Ъ' not in pt:
                continue
            p_has_lower = any(c.islower() and scripts._is_cyrillic_char(c) for c in pt)
            p_all_upper = not p_has_lower and any(c.isupper() and scripts._is_cyrillic_char(c) for c in pt)
            chars_p = list(pt)
            changed = False
            for idx_c, ch in enumerate(chars_p):
                if ch not in ('ъ', 'Ъ'):
                    continue
                nxt_ch = chars_p[idx_c + 1].lower() if idx_c + 1 < len(chars_p) else ''
                is_pre_cons = nxt_ch in _cyr_cons
                is_word_end = (p is w_parts[-1]) and not any(c.isalpha() for c in chars_p[idx_c + 1:])
                is_mixed_cap = (ch == 'Ъ' and p_has_lower and not is_word_end)
                if is_mixed_cap or is_pre_cons:
                    chars_p[idx_c] = 'Ѣ' if (p_all_upper and ch == 'Ъ') else 'ѣ'
                    changed = True
            if changed:
                p['text'] = ''.join(chars_p)

        # 2b. Impossible Cyrillic word-final `ьъ` -> `ъ` (even across system breaks), plus `ь` -> `ъ` when stripping hits `vmap`
        last_p = w_parts[-1]
        lt = last_p.get('text', '')
        lt_core = lt.strip(STOPS + '\'"‘’“”()[]')
        full_core = ''.join(p.get('text', '').strip(STOPS + '\'"‘’“”()[]') for p in w_parts)
        if lt_core.lower().endswith('ьъ'):
            m_db = re.search(r'(ьъ)([^A-Za-zА-Яа-яЁёІіѢѣ]*)$', lt, flags=re.IGNORECASE)
            if m_db:
                rep_h = 'Ъ' if m_db.group(1)[0].isupper() else 'ъ'
                last_p['text'] = lt[:m_db.start()] + rep_h + m_db.group(2)
                lt = last_p['text']
                lt_core = lt.strip(STOPS + '\'"‘’“”()[]')
                full_core = ''.join(p.get('text', '').strip(STOPS + '\'"‘’“”()[]') for p in w_parts)
        if lt_core.lower().endswith(('ь', 'ьъ')) and full_core:
            sk_cur = _non_eng_skeleton(full_core, 'rus')
            sk_hard = _non_eng_skeleton(re.sub(r'[ьъ]+$', '', full_core, flags=re.IGNORECASE), 'rus')
            if sk_cur not in vmap and sk_hard in vmap:
                m_end = re.search(r'([ьъ]+)([^A-Za-zА-Яа-яЁёІіѢѣ]*)$', lt, flags=re.IGNORECASE)
                if m_end:
                    rep_h = 'Ъ' if m_end.group(1)[0].isupper() else 'ъ'
                    last_p['text'] = lt[:m_end.start()] + rep_h + m_end.group(2)
                    full_core = ''.join(p.get('text', '').strip(STOPS + '\'"‘’“”()[]') for p in w_parts)

        # 2c. Conservative 1-edit Slavonic repairs (`Гли` -> `Гди`, `смер-т-ю` -> `смер-ті-ю`, `Крѣп-ки` -> `Крѣп-кій`)
        sk_now = _non_eng_skeleton(full_core, 'rus')
        if sk_now and sk_now not in vmap:
            if len(w_parts) == 1:
                if len(sk_now) >= 4:
                    mended_s = _mend_non_eng_word(last_p['text'], float(last_p.get('sure', 0.0)), code)
                    if mended_s != last_p['text']:
                        last_p['text'] = mended_s
                elif 2 <= len(sk_now) <= 3 and sk_now not in _NE_SHORT_WORDS and not last_p.get('join'):
                    su_s = float(last_p.get('sure', 0.0))
                    hits_s = [
                        k for k in by_len.get(3, ())
                        if k[0] == sk_now[0] and k[-1] == sk_now[-1] and _edit_dist(sk_now, k, 1) == 1
                        and (su_s < 72.0 or not any(c in 'аеиоуыэюя' for c in (set(sk_now) ^ set(k))))
                    ]
                    if len(hits_s) == 1:
                        canon_s = vmap[hits_s[0]]
                        if last_p['text'].strip(STOPS + '\'"‘’“”()[]')[:1].isupper():
                            canon_s = canon_s[:1].upper() + canon_s[1:]
                        last_p['text'] = re.sub(r'[А-Яа-яЁёІіѢѣ]+', canon_s, last_p['text'], count=1)
            elif len(w_parts) >= 2 and len(sk_now) >= 3:
                # Middle 1-letter `т` before `ю` (`смер-т-ю` -> `смер-ті-ю`)
                if len(w_parts) >= 3 and w_parts[-2]['text'].strip(STOPS).lower() == 'т' and w_parts[-1]['text'].strip(STOPS).lower() == 'ю':
                    cand_sk = _non_eng_skeleton(
                        ''.join(p['text'].strip(STOPS) for p in w_parts[:-2]) + 'тію', 'rus'
                    )
                    if cand_sk in vmap:
                        t_mid = w_parts[-2]['text']
                        w_parts[-2]['text'] = ('Ті' if t_mid[:1].isupper() else 'ті') + t_mid[1:]
                # 2-syllable OOV Slavonic liturgical word recovery via general `vmap` skeleton + onset split.
                elif len(w_parts) == 2 and not w_parts[-1].get('join'):
                    p0_core = w_parts[0]['text'].strip(STOPS + '\'"‘’“”()[]')
                    p0_sk = _non_eng_skeleton(p0_core, 'rus')
                    p1_sk = _non_eng_skeleton(lt_core, 'rus')
                    min_su2 = min(float(p.get('sure', 100.0)) for p in w_parts)
                    cands2 = []
                    if len(p0_sk) >= 2 and p1_sk:
                        for k in vmap:
                            if len(k) < 5 or not k.startswith(p0_sk[:2]):
                                continue
                            if len(p1_sk) <= 2 and p1_sk[0] in k[2:-1]:
                                sp_k = k.rfind(p1_sk[0], 2)
                                if (len(p1_sk) == 1 or _edit_dist(p1_sk, k[sp_k:], 1) <= 1) and _edit_dist(p0_sk, k[:sp_k], 2) <= 2:
                                    cands2.append((_edit_dist(sk_now, k, 4), k))
                            elif min_su2 < 25.0 and len(sk_now) >= 5 and k[-1] == p1_sk[-1] \
                                    and abs(len(k) - len(sk_now)) <= 2 and _edit_dist(sk_now, k, 4) <= 4:
                                cands2.append((_edit_dist(sk_now, k, 4), k))
                    if cands2:
                        cands2.sort()
                        best_d2 = cands2[0][0]
                        best_ks2 = [k for d, k in cands2 if d == best_d2]
                        if len(best_ks2) == 1:
                            canon_k = vmap[best_ks2[0]]
                            if p1_sk and p1_sk[0] in canon_k[2:-1]:
                                split_c = canon_k.rfind(p1_sk[0], 2)
                            else:
                                # Split at onset consonant(s) before final syllable vowel
                                cyr_vow = set('аеиоуыэюяѣіѵ')
                                v_last = max((vi for vi in range(len(canon_k) - 1) if canon_k[vi] in cyr_vow), default=max(2, len(canon_k) // 2))
                                split_c = v_last
                                if split_c > 2 and canon_k[split_c - 1] not in cyr_vow:
                                    split_c -= 1
                            new_p0, new_p1 = canon_k[:split_c], canon_k[split_c:]
                            if p0_core.isupper():
                                new_p0, new_p1 = new_p0.upper(), new_p1.upper()
                            elif p0_core[:1].isupper():
                                new_p0 = new_p0[:1].upper() + new_p0[1:]
                            w_parts[0]['text'] = re.sub(r'[А-Яа-яЁёІіѢѣ]+', new_p0, w_parts[0]['text'], count=1)
                            w_parts[1]['text'] = re.sub(r'[А-Яа-яЁёІіѢѣ]+', new_p1, lt, count=1)
                # Last syllable 1-edit fix when whole hyphenated word hits `vmap` (e.g. `да-ро-вавь`)
                elif len(sk_now) >= 6:
                    cands_h = [k for k in by_len.get(len(sk_now), ()) if _edit_dist(sk_now, k, 1) == 1]
                    if len(cands_h) == 1:
                        t_k = cands_h[0]
                        pref_len = len(_non_eng_skeleton(''.join(p['text'].strip(STOPS) for p in w_parts[:-1]), 'rus'))
                        if t_k[:pref_len] == sk_now[:pref_len]:
                            suf_new = t_k[pref_len:]
                            suf_old = sk_now[pref_len:]
                            if len(suf_new) == len(suf_old) and lt_core:
                                out_ch = []
                                for oc, nc in zip(lt_core, suf_new):
                                    out_ch.append(nc.upper() if oc.isupper() else nc)
                                if len(lt_core) > len(suf_new):
                                    out_ch.extend(lt_core[len(suf_new):])
                                m_tr = re.match(r'^([^A-Za-zА-Яа-яЁёІіѢѣ]*)(.*?)([^A-Za-zА-Яа-яЁёІіѢѣ]*)$', lt)
                                if m_tr:
                                    last_p['text'] = m_tr.group(1) + ''.join(out_ch) + m_tr.group(3)
    return out


_DEFAULT_PICK = _pick


def _mask_music(part: np.ndarray, band: dict, top: int, first: int,
                heads: list[dict], bars: dict, space: float) -> np.ndarray | None:
    """Erases detected noteheads, ledger lines, stems, and crossing barlines colliding with a lyric band's
    upper or lower margins while keeping the central letter core intact. Returns None if no ink was cleared."""
    if part.size == 0 or (not heads and not bars):
        return None
    h, w = part.shape[:2]
    b_top = float(band['top'] - top)
    b_bot = float(band['bottom'] - top)
    bh = max(1.0, b_bot - b_top)
    core_y0 = int(round(b_top + 0.28 * bh))
    core_y1 = int(round(b_bot - 0.28 * bh))
    safe_y0 = int(round(b_top + 0.40 * bh))
    safe_y1 = int(round(b_bot - 0.40 * bh))
    out = part.copy()
    cleared = 0
    for hd in heads:
        pad_x = int(round(0.65 * space)) if hd.get('is_breve') else 2
        hx0 = int(hd['x0']) - first - pad_x
        hx1 = int(hd['x1']) - first + pad_x + 1
        hy0 = int(hd['y0']) - top - 2
        hy1 = int(hd['y1']) - top + 3
        if hx1 > 0 and hx0 < w and hy1 > 0 and hy0 < h:
            cy_loc = float(hd['cy']) - top
            cx0, cx1 = max(0, hx0), min(w, hx1)
            if cy_loc <= b_top + 0.22 * bh:
                # Notehead sitting on top margin of lyric row (e.g. low melody D4/C4 touching lyric ascenders).
                ry0, ry1 = max(0, hy0), min(h, min(hy1, safe_y0))
                if ry1 > ry0 and cx1 > cx0:
                    cleared += int((out[ry0:ry1, cx0:cx1] < 180).sum())
                    out[ry0:ry1, cx0:cx1] = 255
                # Erase attached ledger line right across the notehead center if still above core_y0.
                if cy_loc < core_y0:
                    lx0 = max(0, int(hd['x0'] - 0.35 * space) - first)
                    lx1 = min(w, int(hd['x1'] + 0.35 * space) - first + 1)
                    ly0 = max(0, int(round(cy_loc)) - 3)
                    ly1 = min(h, min(int(round(cy_loc)) + 4, core_y0))
                    if ly1 > ly0 and lx1 > lx0:
                        cleared += int((out[ly0:ly1, lx0:lx1] < 180).sum())
                        out[ly0:ly1, lx0:lx1] = 255
            elif cy_loc >= b_bot - 0.22 * bh:
                # Notehead sitting on bottom margin of lyric row (e.g. high Tenor ledger notes touching descenders).
                ry0, ry1 = max(0, max(hy0, safe_y1)), min(h, hy1)
                if ry1 > ry0 and cx1 > cx0:
                    cleared += int((out[ry0:ry1, cx0:cx1] < 180).sum())
                    out[ry0:ry1, cx0:cx1] = 255
                if cy_loc > core_y1:
                    lx0 = max(0, int(hd['x0'] - 0.35 * space) - first)
                    lx1 = min(w, int(hd['x1'] + 0.35 * space) - first + 1)
                    ly0 = max(0, max(int(round(cy_loc)) - 3, core_y1))
                    ly1 = min(h, int(round(cy_loc)) + 4)
                    if ly1 > ly0 and lx1 > lx0:
                        cleared += int((out[ly0:ly1, lx0:lx1] < 180).sum())
                        out[ly0:ly1, lx0:lx1] = 255
        for st in hd.get('stems') or ():
            sx = int(round(st['x'])) - first
            if not (-2 <= sx <= w + 2):
                continue
            sy0 = int(min(hd['cy'], st['end'])) - top
            sy1 = int(max(hd['cy'], st['end'])) - top + 1
            if sy1 <= 0 or sy0 >= h:
                continue
            sc0, sc1 = max(0, sx - 2), min(w, sx + 3)
            # Clear stem portions strictly above/below letter core.
            if sy0 < core_y0:
                ry0, ry1 = max(0, sy0), min(h, min(sy1, core_y0))
                if ry1 > ry0 and sc1 > sc0:
                    cleared += int((out[ry0:ry1, sc0:sc1] < 180).sum())
                    out[ry0:ry1, sc0:sc1] = 255
            if sy1 > core_y1:
                ry0, ry1 = max(0, max(sy0, core_y1)), min(h, sy1)
                if ry1 > ry0 and sc1 > sc0:
                    cleared += int((out[ry0:ry1, sc0:sc1] < 180).sum())
                    out[ry0:ry1, sc0:sc1] = 255
    return out if cleared >= 12 else None


def _deskew_crop(part: np.ndarray, shear: float = -0.20) -> np.ndarray:
    """Applies a gentle horizontal shear around the vertical midpoint to straighten forward-slanted cursive text."""
    if part.size == 0:
        return part
    h, w = part.shape[:2]
    mat = np.array([[1.0, shear, -shear * (h * 0.5)], [0.0, 1.0, 0.0]], dtype=np.float32)
    return cv2.warpAffine(part, mat, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def _score_lang_probe(
    words_raw: list[tuple[str, float, float, float]],
    lg: str,
    eng_known: dict[str, int] | None = None,
) -> float:
    """Scores a monolingual Tesseract reading of one lyric band for per-band script routing."""
    if not words_raw:
        return 0.0
    nat_total = 0
    score = 0.0
    vow_words = 0
    for tok, _, _, su in words_raw:
        core_raw = tok.replace('|', '').strip(LINES)
        if not core_raw or all(c in JOINS + LINES + '.,\u0640' for c in core_raw):
            continue
        has_bar_p = any(c in '[]{}|/' for c in core_raw)
        core = ''.join(c for c in core_raw if c not in '[]{}|/')
        if not core or all(c in JOINS + LINES + '.,\u0640' for c in core):
            continue
        nat, foreign = scripts.count_lang_script_letters(lg, core)
        if nat + foreign == 0:
            if any(c.isdigit() for c in core):
                score -= 15.0
            continue
        has_bad_sym = any(c in '@#$%^&*=+<>~\\' for c in core)
        has_mix_dig = any(c.isdigit() for c in core)
        lets_only = [c for c in core if scripts.is_lyric_letter(c)]
        n_up = sum(c.isupper() for c in lets_only)
        weird_case = (
            any(a.islower() and b.isupper() for a, b in zip(lets_only, lets_only[1:]))
            or (len(lets_only) >= 4 and 2 <= n_up < len(lets_only))
        )
        eff_su = max(48.0, float(su)) if (lg == 'ara' and nat >= 2 and not has_bad_sym and not has_mix_dig) else float(su)
        arch_grc = lg in ('grc', 'ell') and any(c in 'ϑϐϖϗ' for c in core)
        if foreign > 0 or has_bad_sym or has_mix_dig or weird_case or arch_grc:
            pen_dig = 38.0 if (has_mix_dig and lg != 'ara') else 22.0
            pen_arch = 15.0 if arch_grc else 0.0
            score += 0.25 * nat * eff_su - pen_dig - pen_arch - 15.0 * foreign
        else:
            score += nat * eff_su - (8.0 if has_bar_p else 0.0)
            nat_total += nat
            alpha_tok = ''.join(c.lower() for c in lets_only)
            if len(alpha_tok) >= 2 and scripts.has_vowel_or_abjad(alpha_tok):
                vow_words += 1
    if vow_words == 0 and nat_total < 3:
        score *= 0.35
    if lg in ('rus', 'chu', 'grc', 'ell', 'ara') and nat_total >= 3:
        lkey_p = 'ara' if lg == 'ara' else ('grc' if lg in ('grc', 'ell') else 'rus')
        vmap_p, _ = _liturgical_index(lg)
        if vmap_p:
            lit_lets = 0
            cur_tok_a = ''
            for tok_w, _, _, _ in words_raw:
                t_c = ''.join(c for c in tok_w if c not in '[]{}|/')
                has_j = t_c.rstrip().endswith(tuple(JOINS)) or (t_c.strip() in tuple(JOINS))
                cur_tok_a += t_c.replace('-', '').replace('—', '')
                if not has_j:
                    sk_w = _non_eng_skeleton(cur_tok_a, lkey_p)
                    if sk_w in vmap_p or (lkey_p == 'rus' and sk_w.endswith('ь') and sk_w[:-1] in vmap_p):
                        lit_lets += len(sk_w)
                    cur_tok_a = ''
            if cur_tok_a:
                sk_w = _non_eng_skeleton(cur_tok_a, lkey_p)
                if sk_w in vmap_p:
                    lit_lets += len(sk_w)
            score += 18.0 * lit_lets
    if lg == 'eng' and eng_known:
        syls_e = _syllables(words_raw, eng_known)
        held_e, tot_e = _held(syls_e, eng_known)
        has_k3 = any(
            len(''.join(c for p in w for c in p['text'].lower() if c.isalpha())) >= 3
            and ''.join(c for p in w for c in p['text'].lower() if c.isalpha()) in eng_known
            for w in _read_words(syls_e)
        )
        if tot_e >= 4 and held_e >= 0.42 * tot_e and has_k3:
            score += 18.0 * held_e
        elif tot_e >= 6 and held_e <= 0.15 * tot_e and vow_words < 3:
            score *= 0.65
    return score


def _has_glyph_ink(strip: np.ndarray) -> bool:
    """True when a lyric strip contains at least one non-punctuation/non-barline ink component."""
    if strip is None or strip.size == 0 or int(np.count_nonzero(strip < 200)) < 3:
        return False
    H = max(1, int(strip.shape[0]))
    inv = (strip < 190).astype(np.uint8)
    cnt, _, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    for k in range(1, cnt):
        _, _, w, h, area = (int(v) for v in stats[k])
        if area < 3:
            continue
        if max(w, h) <= max(5, int(round(0.18 * H))):
            continue
        if h <= max(4, int(round(0.16 * H))) and w >= 2 * h:
            continue
        if w <= max(4, int(round(0.12 * H))) and h >= 2 * w and area >= 0.72 * w * h:
            continue
        return True
    return False


def _score_auto_probe(
    words_raw: list[tuple[str, float, float, float]],
    lg: str,
    eng_known: dict[str, int] | None = None,
) -> dict:
    """Scores a candidate monolingual Tesseract reading for `--language auto` script detection."""
    if not words_raw:
        return {
            'score': -100.0, 'nat': 0, 'foreign': 0, 'mean_conf': 0.0,
            'lit_hits': 0, 'eng_held': 0, 'eng_tot': 0, 'ron_diac': 0,
        }
    code = scripts.LANGUAGE_ALIASES.get(lg.lower(), lg.lower())
    lkey = (
        'ara' if code == 'ara'
        else ('grc' if code in ('grc', 'ell')
              else ('rus' if code in ('rus', 'chu', 'ukr', 'bul', 'srp') else ''))
    )
    vmap = _liturgical_index(code)[0] if lkey else {}
    nat_total = 0
    foreign_total = 0
    conf_sum = 0.0
    score = 0.0
    vow_words = 0
    lit_hits = 0
    ron_diac = 0
    short_ara_frags = 0
    ara_tok_count = 0
    hyphen_tokens = 0
    # Reassemble hyphen-joined syllables into whole words for liturgical vocabulary matching
    # (e.g. 'Κύ' + '-' + 'ρι' + '-' + 'ε' -> 'Κύριε', 'Хрі' + '-' + 'стосъ' -> 'Хрістосъ').
    joined_words: list[str] = []
    cur_join = ''
    expect_join = False
    for tok, _, _, su in words_raw:
        core = tok.replace('|', '').strip(LINES)
        if not core:
            continue
        if all(c in JOINS + LINES + '.,\u0640' for c in core):
            if any(c in JOINS for c in core):
                hyphen_tokens += 1
                expect_join = True
            continue
        nat, foreign = scripts.count_lang_script_letters(lg, core)
        foreign_total += foreign
        if nat + foreign == 0:
            if any(c.isdigit() for c in core):
                score -= 15.0
            continue
        has_bad_sym = any(c in '@#$%^&*=+<>~\\{}/[]' for c in core)
        has_mix_dig = any(c.isdigit() for c in core)
        lets_only = [c for c in core if scripts.is_lyric_letter(c)]
        n_up = sum(c.isupper() for c in lets_only)
        weird_case = (
            any(a.islower() and b.isupper() for a, b in zip(lets_only, lets_only[1:]))
            or (len(lets_only) >= 4 and 2 <= n_up < len(lets_only))
        )
        # Only floor Arabic confidence for genuine vocalized/real words (su >= 40, or harakat with su >= 15);
        # never reward low-confidence Arabic hallucinations on non-Arabic or punctuation text!
        has_harakat = code == 'ara' and any(0x064B <= ord(c) <= 0x065F for c in core)
        if code == 'ara' and nat >= 2 and not has_bad_sym and not has_mix_dig and ((has_harakat and float(su) >= 15.0) or float(su) >= 40.0):
            eff_su = max(48.0, float(su))
        else:
            eff_su = float(su)
        if foreign > 0 or has_bad_sym or has_mix_dig or weird_case:
            score += 0.25 * nat * eff_su - 22.0 - 15.0 * foreign
            if cur_join:
                joined_words.append(cur_join)
                cur_join = ''
            expect_join = False
        else:
            score += nat * eff_su
            nat_total += nat
            conf_sum += nat * eff_su
            alpha_tok = ''.join(c.lower() for c in lets_only)
            if len(alpha_tok) >= 2 and scripts.has_vowel_or_abjad(alpha_tok):
                vow_words += 1
            if code == 'ron':
                ron_diac += scripts.count_romanian_diacritics(core)
            if code == 'ara':
                ara_tok_count += 1
                if nat <= 2 and not has_harakat:
                    short_ara_frags += 1
            starts_h = core[:1] in JOINS
            ends_h = core[-1:] in JOINS
            if starts_h or ends_h:
                hyphen_tokens += 1
            clean_piece = ''.join(ch for ch in core if ch not in JOINS + STOPS + ' \'"‘’“”()[]')
            if expect_join or starts_h:
                cur_join += clean_piece
            else:
                if cur_join:
                    joined_words.append(cur_join)
                cur_join = clean_piece
            expect_join = ends_h
    if cur_join:
        joined_words.append(cur_join)
    if vow_words == 0 and nat_total < 3:
        score *= 0.35
    if vmap:
        for jw in joined_words:
            sk = _non_eng_skeleton(jw, lkey)
            if len(sk) >= (2 if lkey == 'ara' else 3) and sk in vmap:
                lit_hits += len(sk)
        score += 18.0 * lit_hits
    # Guard against Greek/Latin hyphenated or noise tokens hallucinated as Arabic fragments without liturgical hits
    if code == 'ara' and lit_hits == 0 and (vow_words == 0 or (hyphen_tokens >= 2 and ara_tok_count >= 3 and short_ara_frags >= 0.5 * ara_tok_count)):
        score *= 0.55
    eng_held = 0
    eng_tot = 0
    mean_conf = (conf_sum / nat_total) if nat_total > 0 else 0.0
    if nat_total == 0:
        return {
            'score': -100.0, 'nat': 0, 'foreign': foreign_total, 'mean_conf': 0.0,
            'lit_hits': 0, 'eng_held': 0, 'eng_tot': 0, 'ron_diac': 0,
        }
    if code == 'eng' and eng_known:
        syls_e = _syllables(words_raw, eng_known)
        eng_held, eng_tot = _held(syls_e, eng_known)
        eng_words = [''.join(c for p in w for c in p['text'].lower() if c.isalpha()) for w in _read_words(syls_e)]
        eng_words = [w for w in eng_words if w]
        has_k3 = any(len(w) >= 3 and w in eng_known for w in eng_words)
        if eng_tot >= 4 and eng_held >= 0.42 * eng_tot and has_k3:
            score += 18.0 * eng_held
        elif 1 <= eng_tot <= 3 and foreign_total == 0 and eng_held == eng_tot and mean_conf >= 70.0 \
                and eng_words and all(eng_known.get(w, 0) >= 200 for w in eng_words):
            score += 25.0 * eng_held
    elif code == 'ron' and ron_diac > 0 and mean_conf >= 65.0:
        score += 65.0 * min(ron_diac, 6)
    if (mean_conf < 25.0 or nat_total < 2 or (vow_words == 0 and mean_conf < 60.0)) and lit_hits == 0 and eng_held == 0:
        score = min(score, 0.0)
    return {
        'score': score,
        'nat': nat_total,
        'foreign': foreign_total,
        'mean_conf': mean_conf,
        'lit_hits': lit_hits,
        'eng_held': eng_held,
        'eng_tot': eng_tot,
        'ron_diac': ron_diac,
    }


def _select_auto_indices(
    items_meta: list[tuple[int, int, int, int, bool]],
    page_height: int,
    max_samples: int = 6,
    staves: list[dict] | None = None,
    space: float = 0.0,
) -> list[int]:
    """Deterministically selects up to `max_samples` representative lyric rows spanning early, middle,
    and late pairs (covering both Verse 1 and Verse 2 on bilingual stacked-verse pages).

    When `staves` and `space` are provided (Western OMR pages), prioritizes genuine under-staff lyric
    bands (first 2 bands directly under each staff) so page titles, composer credits, and copyright
    footers never hijack script detection.
    """
    valid = [it for it in items_meta if it[2] > it[1] and it[3] > 0]
    if not valid:
        return []
    if staves and space > 0.0:
        by_staff: dict[int, list[tuple[int, int, int, int, bool]]] = {}
        for it in valid:
            _, b_top, b_bot, _, _ = it
            over = [si for si, st in enumerate(staves) if st['rows'][4] < b_top]
            if not over:
                continue  # above staff 0 -> title/header, not a lyric row
            up_i = max(over, key=lambda si: staves[si]['rows'][4])
            gap_up = float(b_top) - float(staves[up_i]['rows'][4])
            # Exclude inter-hymn titles hugging the next staff below and distant bottom footers
            if gap_up > 9.0 * space:
                continue
            by_staff.setdefault(up_i, []).append(it)
        under_staff: list[tuple[int, int, int, int, bool]] = []
        for si in sorted(by_staff, key=lambda k: staves[k]['rows'][4]):
            s_bands = sorted(by_staff[si], key=lambda it: it[1])
            s_bot = float(staves[si]['rows'][4])
            kept_s: list[tuple[int, int, int, int, bool]] = []
            for it in s_bands:
                if not kept_s:
                    if float(it[1]) - s_bot > 5.5 * space:
                        continue
                    kept_s.append(it)
                else:
                    prev_h = max(space, float(kept_s[-1][2] - kept_s[-1][1]))
                    if float(it[1] - kept_s[-1][2]) <= 3.0 * prev_h:
                        kept_s.append(it)
                    if len(kept_s) >= 2:
                        break
            under_staff.extend(kept_s)
        if under_staff:
            valid = under_staff
    if page_height > 0:
        non_footer = [it for it in valid if it[1] <= 0.93 * page_height]
        if non_footer:
            valid = non_footer
    max_w = max(it[3] for it in valid)
    wide = [it for it in valid if not it[4] and it[3] >= 0.25 * max_w]
    pool = wide if len(wide) >= 2 else valid
    n = len(pool)
    if n <= max_samples:
        return [it[0] for it in pool]
    mid = (n // 2) - ((n // 2) % 2)
    mid = max(2, min(n - 2, mid))
    late = max(mid + 2, n - 2) if n >= 6 else max(0, n - 2)
    late = min(late, n - 2)
    raw_pos = [0, 1, mid, min(n - 1, mid + 1), late, min(n - 1, late + 1)]
    seen: set[int] = set()
    picked: list[int] = []
    for pos in raw_pos:
        if 0 <= pos < n and pos not in seen:
            seen.add(pos)
            picked.append(pool[pos][0])
            if len(picked) >= max_samples:
                break
    return picked


def _aggregate_auto_band_votes(
    band_metrics: list[dict[str, dict]],
    candidates: list[str],
) -> str:
    """Aggregates per-band script probe scores into a canonical monolingual or bilingual Tesseract spec."""
    if not band_metrics:
        return 'eng' if 'eng' in candidates else (candidates[0] if candidates else LANGUAGE)
    won_score: dict[str, float] = {}
    won_bands: dict[str, int] = {}
    strong_wins: dict[str, list[tuple[dict, dict[str, dict]]]] = {}
    raw_total: dict[str, float] = {}

    for m_by_lg in band_metrics:
        if not m_by_lg:
            continue
        for lg, met in m_by_lg.items():
            raw_total[lg] = raw_total.get(lg, 0.0) + max(0.0, float(met['score']))
        ranked = sorted(m_by_lg.items(), key=lambda kv: (kv[1]['score'], kv[1]['nat']), reverse=True)
        w_lg, w_m = ranked[0]
        # Only let Romanian beat English on a Latin band when it has genuine diacritics AND higher
        # confidence than English (preventing spurious 1-2 diacritic hallucinations on transliteration
        # accents like 'Hristós voskrése' from hijacking English/Latin bands).
        if w_lg == 'ron' and 'eng' in m_by_lg:
            eng_m = m_by_lg['eng']
            eng_lex_ok = eng_m.get('eng_tot', 0) >= 4 and eng_m.get('eng_held', 0) >= 0.35 * eng_m['eng_tot']
            ron_genuine = (
                not eng_lex_ok
                and (
                    (w_m.get('ron_diac', 0) >= 2 and w_m['mean_conf'] >= eng_m['mean_conf'] + 1.0)
                    or (w_m.get('ron_diac', 0) >= 1 and w_m['nat'] <= 18 and w_m['mean_conf'] >= eng_m['mean_conf'] + 4.0)
                )
            )
            if not ron_genuine:
                w_lg = 'eng'
                w_m = eng_m
                rest = [kv for kv in ranked if kv[0] not in ('eng', 'ron')]
                r_sc = rest[0][1]['score'] if rest else 0.0
            else:
                r_sc = ranked[1][1]['score'] if len(ranked) > 1 else 0.0
        else:
            r_sc = ranked[1][1]['score'] if len(ranked) > 1 else 0.0
        min_nat = 3 if w_lg == 'ara' else 4
        qualifies = (
            w_m['nat'] >= min_nat
            and w_m['score'] >= 220.0
            and (w_m['score'] >= 1.15 * max(0.0, r_sc) or (w_m['score'] - r_sc) >= 100.0)
        )
        if qualifies:
            won_score[w_lg] = won_score.get(w_lg, 0.0) + float(w_m['score'])
            won_bands[w_lg] = won_bands.get(w_lg, 0) + 1
            strong_wins.setdefault(w_lg, []).append((w_m, m_by_lg))

    if not won_score:
        best_raw = max(raw_total.items(), key=lambda kv: kv[1], default=('', 0.0))
        if best_raw[0] and best_raw[1] > 0.0:
            if best_raw[0] == 'ron' and 'eng' in raw_total:
                return 'eng'
            return best_raw[0]
        return 'eng' if 'eng' in candidates else (candidates[0] if candidates else LANGUAGE)

    top_lg = max(won_score, key=lambda lg: (won_score[lg], won_bands[lg]))
    selected = [top_lg]
    top_total = max(1.0, won_score[top_lg])

    for lg2 in sorted((lg for lg in won_score if lg != top_lg), key=lambda lg: won_score[lg], reverse=True):
        clear_wins = 0
        has_non_latin = any(c not in ('eng', 'ron') for c in selected)
        for wm, all_m in strong_wins.get(lg2, ()):
            top_sc_here = max(0.0, float(all_m.get(top_lg, {}).get('score', 0.0)))
            nat_ok = (
                wm['nat'] >= (3 if lg2 == 'ara' else 5)
                or (wm['nat'] >= 4 and (wm.get('lit_hits', 0) >= 3 or wm.get('eng_held', 0) >= 4))
            )
            if not nat_ok or wm['score'] < 260.0:
                continue
            if wm['score'] < 1.30 * top_sc_here:
                continue
            if lg2 == 'ron':
                # Always validate secondary Romanian directly against English (regardless of whether
                # top_lg is 'eng' or a non-Latin script like 'rus'), and require overwhelming multi-diacritic
                # confidence superiority before adding 'ron' alongside 'eng' or a non-Latin script.
                eng_m = all_m.get('eng') or {}
                if eng_m.get('eng_tot', 0) >= 4 and eng_m.get('eng_held', 0) >= 0.30 * eng_m['eng_tot']:
                    continue
                min_diac = 3 if ('eng' in selected or has_non_latin) else 2
                min_conf_gap = 6.0 if ('eng' in selected or has_non_latin) else 3.0
                if wm.get('ron_diac', 0) < min_diac:
                    continue
                if wm['mean_conf'] < eng_m.get('mean_conf', 0.0) + min_conf_gap:
                    continue
                if wm['score'] < 1.15 * max(0.0, float(eng_m.get('score', 0.0))):
                    continue
            clear_wins += 1
        if lg2 == 'ron' and 'eng' in selected and has_non_latin and clear_wins < 2:
            continue
        if clear_wins >= 1 and (won_score[lg2] >= 0.12 * top_total or clear_wins >= 2):
            selected.append(lg2)

    if 'eng' in selected:
        selected = ['eng'] + [c for c in selected if c != 'eng']
    return '+'.join(selected)


def detect_strips_language(
    strips: list[tuple[np.ndarray, float, float]],
    page_height: int = 0,
    eng_known: dict[str, int] | None = None,
) -> tuple[str, dict[str, str | None], dict[str, list[str]]]:
    """Detects the active liturgical script(s) across pre-extracted lyric strips (used by scanned Byzantine
    OCR and standalone `--language auto` checks).

    Returns `(resolved_lang_spec, primary_dir_by_code, extra_dirs_by_code)`.
    """
    eff_init, _, _, primary_by_code, extra_by_code = resolve_ocr_languages('auto')
    if eff_init != 'auto' or not strips:
        resolved = eff_init if eff_init != 'auto' else LANGUAGE
        return resolved, primary_by_code, extra_by_code

    all_have, all_primary, all_extra = _discover_ocr_packs()
    primary_cands, has_ron = scripts.auto_language_candidates(all_have)
    if len(primary_cands) == 1 and not has_ron:
        sole = primary_cands[0]
        return sole, {sole: all_primary.get(sole)}, {sole: all_extra.get(sole, [])}

    if eng_known is None and 'eng' in primary_cands:
        from .lyrics import default_words  # noqa: PLC0415
        eng_known = _known(default_words())

    meta = [
        (
            i,
            int(top_in),
            int(bot_in),
            int(strip.shape[1]) if _has_glyph_ink(strip) else 0,
            False,
        )
        for i, (strip, top_in, bot_in) in enumerate(strips)
    ]
    sample_idxs = _select_auto_indices(meta, page_height=page_height, max_samples=6)
    if not sample_idxs:
        sole = 'eng' if 'eng' in primary_cands else primary_cands[0]
        return sole, {sole: all_primary.get(sole)}, {sole: all_extra.get(sole, [])}

    def _probe_one(task: tuple[int, str, bool]) -> tuple[int, str, list[tuple[str, float, float, float]]]:
        s_idx, lg, spaced = task
        strip, top_in, bot_in = strips[s_idx]
        t_dir = all_primary.get(lg)
        if spaced:
            res = read_spaced_strip(strip, top_in, bot_in, 0.0, 44, '', f'auto_sp_{s_idx}_{lg}', t_dir, lang=lg)
            return s_idx, lg, res
        st_in = _scrub_melisma_underlines(strip, top_in, bot_in, is_ara=(lg == 'ara')) if lg != 'eng' else strip
        raw = [(t, float(l), float(r), su) for t, l, r, su in _line(st_in, '', f'auto_fl_{s_idx}_{lg}', t_dir, lang=lg)]
        if lg != 'eng':
            raw = _clean_non_eng_words(raw, lg)
        return s_idx, lg, raw

    workers = _ocr_workers()
    tasks = [(s_idx, lg, False) for s_idx in sample_idxs for lg in primary_cands]
    pool_size = min(workers, len(tasks)) if workers > 1 else 1
    metrics_by_idx: dict[int, dict[str, dict]] = {s_idx: {} for s_idx in sample_idxs}
    pool_cm = ThreadPoolExecutor(max_workers=pool_size) if pool_size > 1 else contextlib.nullcontext(None)
    with pool_cm as pool:
        results = list(pool.map(_probe_one, tasks)) if pool is not None else [_probe_one(t) for t in tasks]
        for s_idx, lg, words_raw in results:
            metrics_by_idx[s_idx][lg] = _score_auto_probe(words_raw, lg, eng_known if lg == 'eng' else None)

        extra_tasks: list[tuple[int, str, bool]] = []
        for s_idx in sample_idxs:
            mb = metrics_by_idx[s_idx]
            other_best = max(mb.values(), key=lambda m: m['score'], default=None)
            clean_other = (
                other_best is not None
                and other_best['nat'] >= 5
                and other_best['mean_conf'] >= 72.0
                and other_best['score'] >= 320.0
            )
            if not clean_other:
                for lg_fb in ('ara', 'grc', 'rus'):
                    if lg_fb not in primary_cands:
                        continue
                    lm = mb.get(lg_fb) or {}
                    if lm.get('nat', 0) < (4 if lg_fb == 'ara' else 5) or (lg_fb != 'ara' and lm.get('lit_hits', 0) == 0):
                        extra_tasks.append((s_idx, lg_fb, True))
        if has_ron:
            for s_idx in sample_idxs:
                mb = metrics_by_idx[s_idx]
                top_k = max(mb, key=lambda k: mb[k]['score']) if mb else ''
                eng_m = mb.get('eng') or {}
                if top_k == 'eng' and (eng_m.get('eng_tot', 0) < 4 or eng_m.get('eng_held', 0) < 0.40 * max(1, eng_m.get('eng_tot', 0))):
                    extra_tasks.append((s_idx, 'ron', False))
        if extra_tasks:
            extra_res = list(pool.map(_probe_one, extra_tasks)) if pool is not None else [_probe_one(t) for t in extra_tasks]
            for s_idx, lg, words_raw in extra_res:
                m_new = _score_auto_probe(words_raw, lg, eng_known if lg == 'eng' else None)
                if all(m.get('nat', 0) == 0 for m in metrics_by_idx[s_idx].values()):
                    if m_new.get('nat', 0) < 2 or (m_new.get('lit_hits', 0) == 0 and m_new.get('mean_conf', 0.0) < 40.0):
                        m_new['score'] = -100.0
                prev_m = metrics_by_idx[s_idx].get(lg)
                if prev_m is None or m_new['score'] > prev_m['score']:
                    metrics_by_idx[s_idx][lg] = m_new

    resolved = _aggregate_auto_band_votes([metrics_by_idx[i] for i in sample_idxs], primary_cands)
    res_codes = [c for c in resolved.split('+') if c]
    return (
        resolved,
        {c: all_primary.get(c) for c in res_codes},
        {c: all_extra.get(c, []) for c in res_codes},
    )


def read_rows(layers: dict, page: int = 0, lex=None, before: dict | None = None,
              language_spec: str | None = None) -> list[dict]:
    """The syllables of the rows of words of a page, read with Tesseract: {'band': (page, the number of the row),
    'text', 'x0', 'x1', 'join'} each, as scorereader.lyrics.read_words() gives them. With a list of words (`lex`:
    {word: how often}) the words that the list does not hold are mended with it, the list sets where a word ends,
    it chooses between the readings of a row at several sizes, and a list that shows how its words are parted
    (`lex.parts`) parts the words into syllables where the scan shows no hyphen.

    `before` holds the words that the page before left open, for each part (MEND_PAGE): the caller hands the same
    dict to each page of a hymn in turn, and the page leaves its own open words in it for the next one."""
    bands = layers.get('words') or []
    if not bands or not available():
        return []
    grey, space = layers['grey'], layers['space']
    height, width = grey.shape
    known = _known(lex)
    ways = _ways(lex, known)
    raw_spec = scripts.resolve_language(
        language_spec if language_spec is not None else setting('OCR_LANGUAGE', LANGUAGE),
        default=LANGUAGE,
    )
    is_auto = scripts.is_auto_language(raw_spec)
    eff_lang, _, _, primary_by_code, extra_by_code = resolve_ocr_languages(language_spec)
    if is_auto and eff_lang != 'auto':
        layers['detected_language'] = eff_lang
    auto_cands: list[str] = []
    auto_has_ron = False
    if eff_lang == 'auto':
        all_have_auto, _, _ = _discover_ocr_packs()
        auto_cands, auto_has_ron = scripts.auto_language_candidates(all_have_auto)
    eff_langs = [c for c in (auto_cands if eff_lang == 'auto' else eff_lang.split('+')) if c]
    eng_only_box = [scripts.is_english_only(eff_lang) if eff_lang != 'auto' else False]
    others_box: list[list[str]] = [second_files(eff_lang) if eng_only_box[0] else []]
    from . import lyricnet as _lyricnet
    eng_ln_w = _lyricnet.load_weights() if (eff_lang != 'auto' and scripts.has_english(eff_lang)) else None
    ln_w = eng_ln_w if eng_only_box[0] else None
    ln_use_lex = [bool(known)]
    staves_init = layers.get('staves') or []
    workers = _ocr_workers()
    default_lang = language()
    if workers > 1 and eff_lang != 'auto':
        if known:
            _pair_maps(known)
        if known and ways:
            _ways_by_len(known, ways)
        for _lg_warm in eff_langs:
            if _lg_warm != 'eng':
                _liturgical_index(_lg_warm)
    found = []
    pool_size = min(workers, max(1, len(bands) * max(1, len(eff_langs)))) if workers > 1 else 1
    pool_cm = ThreadPoolExecutor(max_workers=pool_size) if pool_size > 1 else contextlib.nullcontext(None)
    with contextlib.nullcontext('') as folder, pool_cm as pool:
        band_lang_boxes: list[str] = [eff_langs[0] if eff_langs else LANGUAGE for _ in bands]
        band_ln_boxes: list[object] = [ln_w for _ in bands]
        band_entries: list[dict] = []
        for number, band in enumerate(bands):
            top, bottom = max(0, int(band['top'] - ROOM[0] * space)), min(height, int(band['bottom'] + ROOM[0] * space) + 1)
            first, last = max(0, int(band['x0'] - ROOM[1] * space)), min(width, int(band['x1'] + ROOM[1] * space) + 1)
            part = grey[top:bottom, first:last]
            if band['bottom'] <= band['top'] or band['x1'] <= band['x0'] or part.size == 0:
                band_entries.append({'empty': True, 'has_ink': False, 'seen_by_lang': {}})
                continue
            has_ink_b = _has_glyph_ink(part)
            if HELD:
                part = _no_held(part, band['top'] - top, band['bottom'] - top)
            bare = None
            if CROSS:
                over = max(0, int(band['top'] - CROSS[0] * space))
                under = min(height, int(band['bottom'] + CROSS[0] * space) + 1)
                bare = _no_cross(part, grey[over:under, first:last], top - over, band['top'] - top, band['bottom'] - top, space)
                if bare is part:
                    bare = None
            clear, dashes = None, []
            if FEW_DASHES and band.get('few'):
                clear, dashes = _no_dashes(part if bare is None else bare, band['top'] - top, band['bottom'] - top, first)
                if not dashes:
                    clear = None
            _ocr_mask_heads = list(layers.get('ocr_heads') or ()) + list(layers.get('ocr_breves') or ())
            nomusic = _mask_music(part if bare is None else bare, band, top, first,
                                  _ocr_mask_heads, layers.get('ocr_bars') or {}, space)
            init_langs = list(eff_langs) + (['ron'] if auto_has_ron and 'ron' not in eff_langs else [])
            seen_by_lang: dict[str, dict[int, list]] = {lg: {} for lg in init_langs}
            band_lock = threading.Lock()

            def _read_for_lang(
                lg: str,
                size: int,
                part=part,
                bare=bare,
                first=first,
                top=top,
                band=band,
                number=number,
                seen_by_lang=seen_by_lang,
                clear=clear,
                dashes=dashes,
                nomusic=nomusic,
                band_lock=band_lock,
                use_lex_override: bool | None = None,
                auto_probe: bool = False,
            ) -> list[tuple[str, float, float, float]]:
                cache_ok = not (auto_probe and bool(staves_init))
                with band_lock:
                    seen_l = seen_by_lang.setdefault(lg, {})
                    if cache_ok and size in seen_l:     # a size under 0: the picture without the ink that crosses the row
                        return seen_l[size]
                files = primary_by_code.get(lg)
                is_eng_only_now = eng_only_box[0]
                extra_l = others_box[0] if is_eng_only_now else extra_by_code.get(lg, [])
                scale_x = 1.0
                if size <= -ENH_LYRICNET:
                    cur_ln_w = band_ln_boxes[number] if lg == 'eng' else None
                    if cur_ln_w is None:
                        res_ln: list = []
                    else:
                        src_ln = nomusic if nomusic is not None else (bare if bare is not None else part)
                        use_l = ln_use_lex[0] if use_lex_override is None else use_lex_override
                        ln_known = known if use_l else None
                        res_ln = _lyricnet.read_line(src_ln, float(first), known=ln_known, weights=cur_ln_w)
                    with band_lock:
                        seen_l[size] = res_ln
                    return res_ln
                if -ENH_LYRICNET < size <= -ENH_DESKEW:
                    tall = -size - ENH_DESKEW
                    src_d = _deskew_crop(nomusic if nomusic is not None else (bare if bare is not None else part))
                    scale = tall / max(1.0, band['bottom'] - band['top'])
                    scale_x = scale
                    crop = _resize_scaled(src_d, scale)
                elif -ENH_DESKEW < size <= -ENH_NOMUSIC:
                    tall = -size - ENH_NOMUSIC
                    if nomusic is None:
                        with band_lock:
                            seen_l[size] = []
                        return []
                    scale = tall / max(1.0, band['bottom'] - band['top'])
                    scale_x = scale
                    crop = _resize_scaled(nomusic, scale)
                elif -ENH_NOMUSIC < size <= -ENH_CHUNK:
                    tall = -size - ENH_CHUNK
                    src_ch = part if (lg == 'ara' or (lg != 'eng' and not is_eng_only_now and (not staves_init or (auto_probe and lg == 'grc')))) else (
                        (part if bare is None else bare) if (lg != 'eng' and not is_eng_only_now) else (
                            nomusic if nomusic is not None else (part if bare is None else bare)
                        )
                    )
                    tall_ch = (max(tall, 48) if lg == 'ara' else max(tall, 44)) if (lg != 'eng' and not is_eng_only_now) else tall
                    if is_eng_only_now or lg == 'eng':
                        res_ch = _chunk_band(src_ch, band['top'] - top, band['bottom'] - top,
                                             first, tall_ch, folder, f'{page}_{number}_{lg}_{size}', files)
                    else:
                        res_ch = read_spaced_strip(src_ch, band['top'] - top, band['bottom'] - top,
                                                   first, tall_ch, folder, f'{page}_{number}_{lg}_{size}',
                                                   files, lang=lg)
                    if cache_ok:
                        with band_lock:
                            seen_l[size] = res_ch
                    return res_ch
                elif -ENH_CHUNK < size <= -ENH_SPLIT:
                    tall = -size - ENH_SPLIT
                    split = _split_upper_crop(part if bare is None else bare, band['top'] - top,
                                              band['bottom'] - top, space)
                    if split is None:
                        with band_lock:
                            seen_l[size] = []
                        return []
                    upper_img, upper_h = split
                    scale = tall / upper_h
                    scale_x = scale
                    crop = _resize_scaled(upper_img, scale)
                elif SECOND and size >= SECOND:      # a size from SECOND on: the picture as it is, a further file
                    idx_f = size // SECOND - 1
                    if idx_f >= len(extra_l):
                        with band_lock:
                            seen_l[size] = []
                        return []
                    picture, tall, files = part, size % SECOND, extra_l[idx_f]
                    scale = tall / max(1.0, band['bottom'] - band['top'])
                    scale_x = scale
                    crop = _resize_scaled(picture, scale)
                elif -ENH_SPLIT < size < -FEW_SIZE:  # the picture without the dashes of a row of few words
                    picture, tall = clear, -size - FEW_SIZE
                    scale = tall / max(1.0, band['bottom'] - band['top'])
                    scale_x = scale
                    crop = _resize_scaled(picture, scale)
                elif -FEW_SIZE <= size <= -ENH_STRETCH:
                    tall = -size - ENH_STRETCH
                    scale = tall / max(1.0, band['bottom'] - band['top'])
                    scale_x = 1.55 * scale
                    src = part
                    if src.size:
                        h_s, w_s = src.shape[:2]
                        dw = max(1, int(round(w_s * scale_x)))
                        dh = max(1, int(round(h_s * scale)))
                        crop = cv2.resize(src, (dw, dh), interpolation=cv2.INTER_CUBIC)
                    else:
                        crop = src
                elif -ENH_STRETCH < size <= -ENH_OTSU:
                    tall = -size - ENH_OTSU
                    scale = tall / max(1.0, band['bottom'] - band['top'])
                    scale_x = scale
                    crop = _enhance_crop(part if bare is None else bare, tall, band['bottom'] - band['top'], 'otsu')
                elif -ENH_OTSU < size <= -ENH_CLAHE:
                    tall = -size - ENH_CLAHE
                    scale = tall / max(1.0, band['bottom'] - band['top'])
                    scale_x = scale
                    crop = _enhance_crop(part if bare is None else bare, tall, band['bottom'] - band['top'], 'clahe')
                else:
                    picture, tall = (part, size) if size > 0 else (bare, -size)
                    if picture is None:
                        with band_lock:
                            seen_l[size] = []
                        return []
                    if (auto_probe or not staves_init) and size > 0 and lg != 'eng' and not is_eng_only_now:
                        picture = _scrub_melisma_underlines(
                            picture, band['top'] - top, band['bottom'] - top, is_ara=(lg == 'ara')
                        )
                    scale = tall / max(1.0, band['bottom'] - band['top'])
                    scale_x = scale
                    crop = _resize_scaled(picture, scale)
                if crop.size == 0:
                    with band_lock:
                        seen_l[size] = []
                    return []
                edge = tall // 2
                crop = cv2.copyMakeBorder(crop, edge, edge, edge, edge, cv2.BORDER_CONSTANT, value=255)
                tag = f'{page}_{number}_{size}' if is_eng_only_now else f'{page}_{number}_{lg}_{size}'
                raw_line = [
                    (text, first + (left - edge) / scale_x, first + (right - edge) / scale_x, sure)
                    for text, left, right, sure in (
                        _line(crop, folder, tag, files)
                        if ((is_eng_only_now and default_lang == 'eng') or lg == default_lang)
                        else _line(crop, folder, tag, files, lang=lg)
                    )
                ]
                if lg != 'eng':
                    raw_line = _clean_non_eng_words(raw_line, lg)
                if -ENH_SPLIT < size < -FEW_SIZE:
                    raw_line = _dashed(raw_line, dashes)
                if cache_ok:
                    with band_lock:
                        seen_l[size] = raw_line
                return raw_line

            band_entries.append({
                'empty': False,
                'has_ink': has_ink_b,
                'band': band,
                'bare': bare,
                'clear': clear,
                'nomusic': nomusic,
                'seen_by_lang': seen_by_lang,
                'read_for_lang': _read_for_lang,
            })

        if eff_lang == 'auto':
            probe_eng_known = known
            if not probe_eng_known and 'eng' in auto_cands:
                from .lyrics import default_words as _default_words  # noqa: PLC0415
                probe_eng_known = _known(_default_words())
            items_meta = [
                (
                    i,
                    int(bands[i]['top']),
                    int(bands[i]['bottom']),
                    int(bands[i]['x1'] - bands[i]['x0']),
                    bool(bands[i].get('few')),
                )
                for i, ent in enumerate(band_entries)
                if not ent['empty'] and ent.get('has_ink', True)
            ]
            sample_idxs = _select_auto_indices(
                items_meta, page_height=height, max_samples=6, staves=staves_init, space=space,
            )
            if not sample_idxs:
                eff_lang = 'eng' if 'eng' in auto_cands else (auto_cands[0] if auto_cands else LANGUAGE)
            else:
                def _run_band_probe(task: tuple[int, str, int]) -> tuple[int, str, list[tuple[str, float, float, float]]]:
                    bi, lg, sz = task
                    return bi, lg, band_entries[bi]['read_for_lang'](lg, sz, auto_probe=True)

                probe_tasks = [(bi, lg, HIGH) for bi in sample_idxs for lg in auto_cands]
                probe_out = (
                    list(pool.map(_run_band_probe, probe_tasks))
                    if (pool is not None and len(probe_tasks) > 1)
                    else [_run_band_probe(t) for t in probe_tasks]
                )
                metrics_by_idx: dict[int, dict[str, dict]] = {bi: {} for bi in sample_idxs}
                for bi, lg, w_raw in probe_out:
                    metrics_by_idx[bi][lg] = _score_auto_probe(
                        w_raw, lg, probe_eng_known if lg == 'eng' else None,
                    )

                extra_probes: list[tuple[int, str, int]] = []
                for bi in sample_idxs:
                    mb = metrics_by_idx[bi]
                    other_best = max(mb.values(), key=lambda m: m['score'], default=None)
                    clean_other = (
                        other_best is not None
                        and other_best['nat'] >= 5
                        and other_best['mean_conf'] >= 72.0
                        and other_best['score'] >= 320.0
                    )
                    if not clean_other:
                        for lg_fb in ('ara', 'grc', 'rus'):
                            if lg_fb not in auto_cands:
                                continue
                            lm = mb.get(lg_fb) or {}
                            if lm.get('nat', 0) < (4 if lg_fb == 'ara' else 5) or (lg_fb != 'ara' and lm.get('lit_hits', 0) == 0):
                                extra_probes.append((bi, lg_fb, -(ENH_CHUNK + HIGH)))
                if auto_has_ron:
                    for bi in sample_idxs:
                        mb = metrics_by_idx[bi]
                        top_k = max(mb, key=lambda k: mb[k]['score']) if mb else ''
                        eng_m = mb.get('eng') or {}
                        if top_k == 'eng' and (
                            eng_m.get('eng_tot', 0) < 4
                            or eng_m.get('eng_held', 0) < 0.40 * max(1, eng_m.get('eng_tot', 0))
                        ):
                            extra_probes.append((bi, 'ron', HIGH))
                if extra_probes:
                    extra_out = (
                        list(pool.map(_run_band_probe, extra_probes))
                        if (pool is not None and len(extra_probes) > 1)
                        else [_run_band_probe(t) for t in extra_probes]
                    )
                    for bi, lg, w_raw in extra_out:
                        m_new = _score_auto_probe(w_raw, lg, probe_eng_known if lg == 'eng' else None)
                        if all(m.get('nat', 0) == 0 for m in metrics_by_idx[bi].values()):
                            if m_new.get('nat', 0) < 2 or (m_new.get('lit_hits', 0) == 0 and m_new.get('mean_conf', 0.0) < 40.0):
                                m_new['score'] = -100.0
                        prev_m = metrics_by_idx[bi].get(lg)
                        if prev_m is None or m_new['score'] > prev_m['score']:
                            metrics_by_idx[bi][lg] = m_new

                eff_lang = _aggregate_auto_band_votes([metrics_by_idx[bi] for bi in sample_idxs], auto_cands)

            layers['detected_language'] = eff_lang
            eff_langs = [c for c in eff_lang.split('+') if c]
            eng_only_box[0] = scripts.is_english_only(eff_lang)
            others_box[0] = second_files(eff_lang) if eng_only_box[0] else []
            if not scripts.has_english(eff_lang):
                known = {}
                ways = None
            eng_ln_w = _lyricnet.load_weights() if scripts.has_english(eff_lang) else None
            ln_w = eng_ln_w if eng_only_box[0] else None
            ln_use_lex[0] = bool(known)
            band_lang_boxes[:] = [eff_langs[0] if eff_langs else LANGUAGE for _ in bands]
            band_ln_boxes[:] = [ln_w for _ in bands]
            if workers > 1:
                if known:
                    _pair_maps(known)
                if known and ways:
                    _ways_by_len(known, ways)
                for _lg_warm in eff_langs:
                    if _lg_warm != 'eng':
                        _liturgical_index(_lg_warm)

        eng_only = eng_only_box[0]
        others = others_box[0]
        readers = []
        seen_dicts: list[dict] = []
        lang_readers_per_band: list[dict[str, object]] = []
        for number, ent in enumerate(band_entries):
            if ent['empty']:
                readers.append((lambda size: [], ()))
                seen_dicts.append({})
                lang_readers_per_band.append({})
                continue
            band = ent['band']
            bare = ent['bare']
            clear = ent['clear']
            nomusic = ent['nomusic']
            seen_by_lang = ent['seen_by_lang']
            _read_for_lang = ent['read_for_lang']
            seen_dicts.append(seen_by_lang.setdefault(band_lang_boxes[number], {}))

            def read(size: int, number=number, _read_for_lang=_read_for_lang) -> list[tuple[str, float, float, float]]:
                return _read_for_lang(
                    band_lang_boxes[number], size,
                    use_lex_override=None if eng_only_box[0] else band_mends[number],
                )

            lang_readers_per_band.append({
                lg: (lambda s, use_lex_override=None, lg=lg, fn=_read_for_lang: fn(lg, s, use_lex_override=use_lex_override))
                for lg in eff_langs
            })
            split_more = (-(ENH_SPLIT + HIGH),) if (band['bottom'] - band['top'] >= 1.80 * space and not band.get('few')) else ()
            nomusic_more = (-(ENH_NOMUSIC + HIGH),) if nomusic is not None else ()
            ln_more = (-(ENH_LYRICNET + HIGH),) if ln_w is not None else ()
            base_more = (
                (() if bare is None else tuple(-size for size in (HIGH,) + tuple(AGAIN or ())))
                + (-(ENH_CLAHE + HIGH), -(ENH_OTSU + HIGH), -(ENH_STRETCH + 56))
                + (tuple(SECOND * (file + 1) + size for file in range(len(others))
                         for size in (HIGH,) + tuple(AGAIN or ())) if known else ())
                + (() if clear is None else tuple(-FEW_SIZE - size for size in (HIGH,) + tuple(AGAIN or ())))
                + split_more
                + nomusic_more
                + (-(ENH_CHUNK + HIGH), -(ENH_DESKEW + HIGH))
                + ln_more
            )
            readers.append((read, base_more))
        staves = layers.get('staves') or []
        if staves:
            bar_cache: dict[tuple[int, int], list[float]] = {}
            marked = []
            for band in bands:
                extra: dict = {'space': space, 'crisp_page': bool(layers.get('crisp_page'))}
                over = [i for i, staff in enumerate(staves) if staff['rows'][4] < band['top']]
                under_s = [i for i, staff in enumerate(staves) if staff['rows'][0] > band['bottom']]
                up_i = max(over, key=lambda i: staves[i]['rows'][4]) if over else None
                dn_i = min(under_s, key=lambda i: staves[i]['rows'][0]) if under_s else None
                if CLEF and up_i is not None:
                    left_s = staves[up_i]['x0']
                    extra['clef'] = (left_s - CLEF[3] * space, left_s + CLEF[0] * space)
                bxs: list[float] = []
                if up_i is not None and dn_i is not None and staves[up_i].get('system') == staves[dn_i].get('system'):
                    key_b = (up_i, dn_i)
                    if key_b not in bar_cache:
                        bar_cache[key_b] = _system_bar_xs(grey, staves[up_i], staves[dn_i], space)
                    bxs = list(bar_cache[key_b])
                if up_i is not None:
                    # Include left system barline/brace edge at staff['x0'] when ink runs through the left edge.
                    lx = float(staves[up_i]['x0'])
                    if not any(abs(lx - bx) <= 0.35 * space for bx in bxs):
                        bxs.append(lx)
                if bxs:
                    extra['bar_xs'] = bxs
                marked.append(dict(band, **extra))
            bands = marked

        band_knowns: list[dict[str, int] | None] = [known for _ in bands]
        band_mends: list[bool] = [False for _ in bands]
        band_ways_list: list[dict[str, tuple[str, ...]] | None] = [ways for _ in bands]
        if eng_only:
            if pool is not None and len(readers) > 1:
                first_reads = list(pool.map(lambda rb: rb[0](HIGH), readers))
                tess_first = list(zip(first_reads, bands))
            else:
                tess_first = [(read(HIGH), band) for (read, _), band in zip(readers, bands)]
            mend = bool(known) and _fits(tess_first, grey, known)
            if not mend and known and ln_w is not None:
                # Probe language with unconstrained CTC (known=None) so non-English Greek/Spanish/Arabic pages
                # never hallucinate English lexicon words (e.g. 'ganesh', 'belay') or falsely trigger English mending.
                tess_sures = [s for words, _ in tess_first for _, _, _, s in words]
                tess_mean = (sum(tess_sures) / len(tess_sures)) if tess_sures else 0.0
                if tess_mean < 68.0 or len(tess_sures) < max(3, len(bands) * 2):
                    ln_use_lex[0] = False
                    if pool is not None and len(readers) > 1:
                        ln_reads = list(pool.map(lambda rb: rb[0](-(ENH_LYRICNET + HIGH)), readers))
                        ln_first = list(zip(ln_reads, bands))
                    else:
                        ln_first = [(read(-(ENH_LYRICNET + HIGH)), band) for (read, _), band in zip(readers, bands)]
                    mend = _fits(ln_first, grey, known)
                    if mend:
                        ln_use_lex[0] = True
                        for seen_d in seen_dicts:
                            seen_d.pop(-(ENH_LYRICNET + HIGH), None)
            ln_use_lex[0] = bool(mend)
            for idx_b in range(len(bands)):
                band_mends[idx_b] = bool(mend)
        else:
            # Multilingual / non-English mode: route each band to its best monolingual script (preventing
            # cross-script lookalike hallucinations on bilingual `eng+...` stacked verses) and isolate English
            # lexicon mending + LyricNet strictly to genuine English bands (never non-Latin or transliteration!).
            ln_use_lex[0] = True
            if pool is not None:
                probe_tasks = [
                    lmap[lg]
                    for lmap in lang_readers_per_band if lmap
                    for lg in eff_langs
                ]
                if len(probe_tasks) > 1:
                    for _f in [pool.submit(fn, HIGH) for fn in probe_tasks]:
                        _f.result()

            def _route_band(idx_b: int):
                read_fn, more_t = readers[idx_b]
                b_cur = bands[idx_b]
                lmap = lang_readers_per_band[idx_b]
                if not lmap:
                    return idx_b, band_lang_boxes[idx_b], b_cur, None, False, None, band_ln_boxes[idx_b], (read_fn, more_t)
                if len(eff_langs) == 1:
                    win_lg = eff_langs[0]
                    best_probe = lmap[win_lg](HIGH)
                else:
                    best_sc = -1e9
                    win_lg = eff_langs[0]
                    best_probe = []
                    for lg in eff_langs:
                        p_hi = lmap[lg](HIGH)
                        sc_hi = _score_lang_probe(p_hi, lg, known if lg == 'eng' else None)
                        p_best, sc_best = p_hi, sc_hi
                        if -HIGH in more_t and any(any(c in '[]{}|/' for c in t) for t, _, _, _ in p_hi):
                            p_bare = lmap[lg](-HIGH)
                            sc_bare = _score_lang_probe(p_bare, lg, known if lg == 'eng' else None)
                            if sc_bare > sc_best:
                                p_best, sc_best = p_bare, sc_bare
                        nat_hi = sum(scripts.count_lang_script_letters(lg, t)[0] for t, _, _, _ in p_hi)
                        if nat_hi < 3 and best_sc < 18.0:
                            p_ch = lmap[lg](-(ENH_CHUNK + HIGH))
                            sc_ch = _score_lang_probe(p_ch, lg, known if lg == 'eng' else None)
                            if sc_ch > sc_best:
                                p_best, sc_best = p_ch, sc_ch
                        if sc_best > best_sc:
                            best_sc = sc_best
                            win_lg = lg
                            best_probe = p_best
                b_new = dict(b_cur, band_lang=win_lg)
                extra_l = extra_by_code.get(win_lg, [])
                sec_more = tuple(
                    SECOND * (file_i + 1) + size
                    for file_i in range(len(extra_l))
                    for size in (HIGH,) + tuple(AGAIN or ())
                )
                if win_lg == 'eng':
                    use_eng_lex = False
                    if known:
                        probe_row = _text_row(best_probe, grey, b_new, known, False)[0]
                        h_p, t_p = _held(probe_row, known)
                        has_k3 = any(
                            len(''.join(c for p in w for c in p['text'].lower() if c.isalpha())) >= 3
                            and ''.join(c for p in w for c in p['text'].lower() if c.isalpha()) in known
                            for w in _read_words(probe_row)
                        )
                        use_eng_lex = bool(MEND) and (
                            (t_p >= 4 and h_p >= 0.35 * t_p and has_k3)
                            or (1 <= t_p <= 3 and h_p == t_p)
                        )
                        if not use_eng_lex and eng_ln_w is not None:
                            p_sures = [s for _, _, _, s in best_probe]
                            p_mean = (sum(p_sures) / len(p_sures)) if p_sures else 0.0
                            if p_mean < 68.0:
                                band_ln_boxes[idx_b] = eng_ln_w
                                ln_probe = lmap['eng'](-(ENH_LYRICNET + HIGH), False)
                                ln_row = _text_row(ln_probe, grey, b_new, known, False)[0]
                                hl_p, tl_p = _held(ln_row, known)
                                if tl_p >= 4 and hl_p >= 0.45 * tl_p:
                                    use_eng_lex = True
                    if use_eng_lex:
                        band_entries[idx_b]['seen_by_lang'].get('eng', {}).pop(-(ENH_LYRICNET + HIGH), None)
                        new_more = more_t + sec_more + ((-(ENH_LYRICNET + HIGH),) if eng_ln_w is not None else ())
                        return idx_b, win_lg, b_new, known, True, ways, eng_ln_w, (read_fn, new_more)
                    new_more_nl = more_t + sec_more + ((-(ENH_LYRICNET + HIGH),) if eng_ln_w is not None else ())
                    return idx_b, win_lg, b_new, None, False, None, eng_ln_w, (read_fn, new_more_nl)
                b_new['non_eng'] = True
                return idx_b, win_lg, b_new, None, False, None, None, (read_fn, more_t + sec_more)

            routed = (list(pool.map(_route_band, range(len(bands))))
                      if (pool is not None and len(bands) > 1)
                      else [_route_band(idx_b) for idx_b in range(len(bands))])
            updated_bands = []
            updated_readers = []
            for idx_b, win_lg, b_new, b_k, b_m, b_w, b_ln, r_pair in routed:
                band_lang_boxes[idx_b] = win_lg
                band_knowns[idx_b] = b_k
                band_mends[idx_b] = b_m
                band_ways_list[idx_b] = b_w
                band_ln_boxes[idx_b] = b_ln
                updated_bands.append(b_new)
                updated_readers.append(r_pair)
            bands = updated_bands
            readers = updated_readers
            mend = any(band_mends)

        under: dict[int, list[tuple[list[dict], float]]] = {}
        under_meta: dict[int, list[tuple[int, dict, object, tuple, object]]] = {}
        under_bands: dict[int, dict] = {}
        # Track the open hyphenated word at row end per part and verse so multi-verse hymns carry across systems.
        opened: dict = before if MEND_PAGE and before is not None else {}
        leaders: dict[int, object] = {}   # maps band index to its opened-word key
        staves = layers.get('staves') or []
        found = [[] for _ in bands]

        def band_above(band: dict) -> int | None:
            over = [index for index, staff in enumerate(staves) if staff['rows'][4] < band['top']]
            return max(over, key=lambda index: staves[index]['rows'][4]) if over else None

        def flush_staff(above_idx: int, pre_opened: dict) -> None:
            rows = under.get(above_idx)
            if not rows:
                return
            meta = under_meta.get(above_idx, [])
            num0 = meta[0][0] if meta else 0
            k0 = band_knowns[num0] if (num0 < len(band_knowns) and band_mends[num0]) else None
            if _stray_first(rows, known=k0):
                rows[0][0].clear()
                voice = staves[above_idx].get('number')
                surviving_idx = [i for i, (r, _) in enumerate(rows) if i > 0 and r]
                if MEND_BEFORE and surviving_idx:
                    for v_idx, i in enumerate(surviving_idx, 1):
                        num_i, band_i, read_i, more_i, twin_i = meta[i]
                        if not (band_knowns[num_i] and band_mends[num_i]):
                            continue
                        old_vk = (voice, i + 1)
                        new_vk = voice if v_idx == 1 else (voice, v_idx)
                        if (pre_opened.get(old_vk) or '') != (pre_opened.get(new_vk) or ''):
                            band_re = dict(band_i)
                            if pre_opened.get(new_vk):
                                band_re['carried'] = pre_opened[new_vk]
                            else:
                                band_re.pop('carried', None)
                            repicked = [
                                dict(syllable, band=(page, num_i))
                                for syllable in _pick(
                                    read_i, grey, band_re,
                                    band_knowns[num_i], band_mends[num_i], band_ways_list[num_i], more_i,
                                )
                            ]
                            if twin_i is not None:
                                twin_row, twin_band = twin_i
                                repicked = _twin_row(repicked, twin_row, band_re, twin_band, grey, space, (page, num_i))
                            found[num_i][:] = repicked
                surviving_pairs = [(i, r) for i, (r, _) in enumerate(rows) if i > 0 and r]
                for v_idx, (orig_i, s_row) in enumerate(surviving_pairs, 1):
                    vk = voice if v_idx == 1 else (voice, v_idx)
                    num_s = meta[orig_i][0] if orig_i < len(meta) else 0
                    opened[vk] = _open(s_row, band_knowns[num_s])
                for k in range(len(surviving_pairs) + 1, len(rows) + 1):
                    opened.pop(voice if k == 1 else (voice, k), None)

        # Group bands in top-to-bottom staff order (preserving band index within each staff) so that
        # _stray_first() and `opened` carryover finalize per staff before the next system of the same voice.
        grouped = [(band_above(band), number, read, more, band)
                   for number, ((read, more), band) in enumerate(zip(readers, bands))]
        grouped.sort(key=lambda item: (-1.0, -1, item[1]) if item[0] is None
                     else (staves[item[0]]['rows'][4], item[0], item[1]))
        pre_picked: dict[int, tuple[str, list[dict]]] = {}
        if pool is not None and len(grouped) > 1 and _pick is _DEFAULT_PICK:
            open_vals_init = {v for v in opened.values() if v}
            unique_open_init = next(iter(open_vals_init)) if len(open_vals_init) == 1 else ''
            seen_voice_init: set = set()
            guess_tasks = []
            for above_g, num_g, read_g, more_g, band_g in grouped:
                g_car = ''
                if MEND_BEFORE and opened:
                    twin_g = band_g.get('twin') if TWIN else None
                    tracks_g = above_g is not None and band_g.get('with') is None and twin_g is None
                    voice_g = staves[above_g].get('number') if tracks_g else None
                    if tracks_g and voice_g not in seen_voice_init:
                        seen_voice_init.add(voice_g)
                        if opened.get(voice_g):
                            g_car = opened[voice_g]
                        elif page > 0 and above_g == 0 and not band_g.get('few') and unique_open_init:
                            g_car = unique_open_init
                    elif not tracks_g and page > 0 and above_g in (None, 0) and not band_g.get('few') and unique_open_init:
                        g_car = unique_open_init
                b_arg = dict(band_g, carried=g_car) if g_car else dict(band_g)
                guess_tasks.append((
                    num_g, g_car, b_arg, read_g,
                    band_knowns[num_g], band_mends[num_g], band_ways_list[num_g], more_g,
                ))

            def _run_spec_pick(item):
                num_g, g_car, b_arg, read_g, bk, bm, bw, more_g = item
                return num_g, g_car, _pick(read_g, grey, b_arg, bk, bm, bw, more_g)

            for num_g, g_car, picked_row in pool.map(_run_spec_pick, guess_tasks):
                pre_picked[num_g] = (g_car, picked_row)
        prev_above: int | None = None
        pre_opened: dict = dict(opened)
        for above, number, read, more, band in grouped:
            if above != prev_above:
                if prev_above is not None:
                    flush_staff(prev_above, pre_opened)
                prev_above = above
                pre_opened = dict(opened)
            b_known = band_knowns[number]
            b_mend = band_mends[number]
            b_ways = band_ways_list[number]
            twin = band.get('twin') if TWIN else None
            tracks = above is not None and band.get('with') is None and twin is None
            if tracks and above in under_bands:
                prev_band = under_bands[above]
                prev_h = max(space, float(prev_band['bottom'] - prev_band['top']))
                gap_prev = float(band['top'] - prev_band['bottom'])
                wide_seam_ok = False
                if not eng_only and 0.0 <= gap_prev <= 6.8 * prev_h and not band.get('few'):
                    pw_b = float(prev_band['x1'] - prev_band['x0'])
                    cw_b = float(band['x1'] - band['x0'])
                    ov_b = min(float(prev_band['x1']), float(band['x1'])) - max(float(prev_band['x0']), float(band['x0']))
                    st_w = max(1.0, float(staves[above]['x1'] - staves[above]['x0']))
                    if pw_b >= 0.40 * st_w and cw_b >= 0.40 * st_w and ov_b >= 0.55 * min(pw_b, cw_b):
                        wide_seam_ok = True
                if not wide_seam_ok:
                    if gap_prev < -0.25 * prev_h or gap_prev > 2.6 * prev_h:
                        tracks = False
                    else:
                        below = [st for st in staves if st['rows'][0] > band['bottom']]
                        if below and gap_prev > 1.5 * space and min(st['rows'][0] for st in below) - band['bottom'] < gap_prev:
                            tracks = False
            verse_num = len(under.get(above, [])) + 1 if tracks else 0
            voice = staves[above].get('number') if tracks else None
            vkey = voice if verse_num == 1 else ((voice, verse_num) if tracks else None)
            if MEND_BEFORE and tracks and opened.get(vkey):
                band = dict(band, carried=opened[vkey])
            elif MEND_BEFORE and page > 0 and above in (None, 0) and not band.get('few'):
                # Top-of-page lyric band (above or directly under staff 0) when its own voice key had no open stem
                # (e.g. staff-count/voice-index shift across a page break): carry the previous page's unique open stem.
                open_vals = {v for v in opened.values() if v}
                if len(open_vals) == 1:
                    band = dict(band, carried=next(iter(open_vals)))
            actual_carried = band.get('carried') or ''
            spec_hit = pre_picked.get(number)
            if spec_hit is not None and spec_hit[0] == actual_carried:
                picked_raw = spec_hit[1]
            else:
                picked_raw = _pick(read, grey, band, b_known, b_mend, b_ways, more)
            row = [dict(syllable, band=(page, number)) for syllable in picked_raw]
            if tracks and row:
                opened[vkey] = _open(row, b_known)
                leaders[number] = vkey
            if twin is not None and twin < len(found):
                # The other half of the row over it (see TWIN): the two readings are one row.
                twin_raw = list(row)
                found[twin][:] = _twin_row(found[twin], row, bands[twin], band, grey, space, (page, twin))
                if twin in leaders:
                    opened[leaders[twin]] = _open(found[twin], band_knowns[twin])
                    for meta_list in under_meta.values():
                        for idx_m, item_m in enumerate(meta_list):
                            if item_m[0] == twin:
                                meta_list[idx_m] = (*item_m[:4], (twin_raw, band))
                row = []
            if row and above is not None and band.get('with') is None and tracks:
                row_letters = sum(sum(scripts.is_lyric_letter(c) for c in s['text']) for s in row)
                win_sure = (sum(sum(scripts.is_lyric_letter(c) for c in s['text']) * s.get('sure', 0.0) for s in row) / row_letters
                            if row_letters else _sure(read(HIGH)))
                under.setdefault(above, []).append((row, win_sure))
                under_meta.setdefault(above, []).append((number, band, read, more, None))
                under_bands[above] = band
            found[number] = row
        if prev_above is not None:
            flush_staff(prev_above, pre_opened)
        # Cross-staff homophonic lyric consensus: on multi-staff systems where two staves print the same
        # homophonic lyric line (e.g. Treble inter-staff lyrics sliced by vertical system barlines while the
        # Bass row below reads cleanly), repair the degraded/truncated row from its clean sibling when
        # spatially-aligned anchor words confirm both staves carry the exact same text.
        if any(band_mends) and known and len(staves) >= 2:
            from difflib import SequenceMatcher as _SM
            sys_primary: dict[int, list[tuple[int, int]]] = {}
            for above_g, num_g, _, _, b_g in grouped:
                if above_g is None or not found[num_g] or not band_mends[num_g] \
                        or b_g.get('with') is not None or b_g.get('twin') is not None:
                    continue
                if num_g not in leaders:
                    continue
                # Only primary (verse-1) row of each staff in each system
                if isinstance(leaders[num_g], tuple):
                    continue
                sid_g = staves[above_g].get('system')
                if sid_g is None:
                    continue
                sid_g = int(sid_g)
                if not any(st_p == above_g for st_p, _ in sys_primary.get(sid_g, ())):
                    sys_primary.setdefault(sid_g, []).append((above_g, num_g))

            def _row_words_x(r_syls: list[dict]) -> list[tuple[str, float, float]]:
                out_w: list[tuple[str, float, float]] = []
                for w_parts in _read_words(r_syls):
                    w_txt = ''.join(ch for p in w_parts for ch in p['text'].lower() if ch.isalpha())
                    if len(w_txt) >= 2:
                        xm = 0.5 * (float(w_parts[0]['x0']) + float(w_parts[-1]['x1']))
                        ws = float(sum(float(p.get('sure', 0.0)) for p in w_parts)) / max(1, len(w_parts))
                        out_w.append((w_txt, xm, ws))
                return out_w

            for _sid_g, pairs_g in sys_primary.items():
                if len(pairs_g) < 2:
                    continue
                scored_g = []
                for st_g, num_g in pairs_g:
                    r_g = found[num_g]
                    h_g, t_g = _held(r_g, known)
                    sr_g = _row_sure(r_g)
                    wx_g = _row_words_x(r_g)
                    x0_g = float(r_g[0]['x0']) if r_g else 0.0
                    x1_g = float(r_g[-1]['x1']) if r_g else 0.0
                    scored_g.append((st_g, num_g, r_g, h_g, t_g, t_g - h_g, sr_g, wx_g, x0_g, x1_g))
                for i_b, (st_b, num_b, r_b, h_b, t_b, oov_b, sr_b, wx_b, x0_b, x1_b) in enumerate(scored_g):
                    best_rep = None
                    for i_g, (st_g, num_g, r_g, h_g, t_g, oov_g, sr_g, wx_g, x0_g, x1_g) in enumerate(scored_g):
                        if i_b == i_g or t_g < 12 or h_g < h_b + 5:
                            continue
                        if h_g / max(1, t_g) < 0.85 or oov_g > 4:
                            continue
                        # Check whether row_b is degraded or truncated compared to row_g.
                        is_oov_bad = oov_b >= oov_g + 4 and (h_b / max(1, t_b)) < 0.80
                        is_low_sure = sr_b < 55.0 and sr_g >= sr_b + 25.0 and sr_g >= 78.0
                        span_g = max(1.0, x1_g - x0_g)
                        span_b = max(1.0, x1_b - x0_b)
                        is_trunc = h_g >= h_b + 8 and span_b < 0.75 * span_g
                        if not (is_oov_bad or is_low_sure or is_trunc):
                            continue
                        # Verify homophonic identity via spatially-aligned matching words.
                        matched_w = []
                        crisp_long_tot = 0
                        crisp_long_hit = 0
                        for wb, xmb, wsb in wx_b:
                            m_ok = any(
                                abs(xmb - xmg) <= 5.5 * space
                                and (wb == wg or (len(wb) >= 3 and len(wg) >= 3 and _SM(None, wb, wg).ratio() >= 0.70))
                                for wg, xmg, _ in wx_g
                            )
                            if m_ok:
                                matched_w.append(wb)
                            if len(wb) >= 4 and wsb >= 82.0 and wb in known:
                                crisp_long_tot += 1
                                if m_ok:
                                    crisp_long_hit += 1
                        if crisp_long_tot >= 2 and crisp_long_hit < 0.5 * crisp_long_tot:
                            continue
                        has_anchors = (
                            (len(matched_w) >= 2 and any(len(w) >= 3 for w in matched_w))
                            or len(matched_w) >= 3
                        )
                        if is_trunc and not (is_oov_bad or is_low_sure):
                            if not (wx_b and len(matched_w) >= 0.70 * len(wx_b)):
                                continue
                        if has_anchors:
                            score_rep = (h_g - oov_g, sr_g)
                            if best_rep is None or score_rep > best_rep[0]:
                                best_rep = (score_rep, r_g)
                    if best_rep is not None:
                        found[num_b][:] = [dict(s, band=(page, num_b)) for s in best_rep[1]]
        if any(band_mends) and known:
            by_voice: dict[object, list[list[dict]]] = {}
            for _, num_g, _, _, _ in grouped:
                if num_g in leaders and found[num_g] and band_mends[num_g]:
                    by_voice.setdefault(leaders[num_g], []).append(found[num_g])
            for v_rows in by_voice.values():
                _mend_cross_row(v_rows, known, ways)
        unmended_rows = [r for idx_r, r in enumerate(found) if r and not band_mends[idx_r]]
        if unmended_rows:
            _mend_page_repeat(unmended_rows)
    out_syls = [syllable for row in found for syllable in row]
    for syl in out_syls:
        t_s = syl.get('text', '')
        if any(c in t_s for c in '()[]'):
            if t_s.count('(') != t_s.count(')'):
                while t_s.startswith('(') and t_s.count('(') > t_s.count(')'):
                    t_s = t_s[1:]
                m_tr = re.match(r'^(.*?)(\)+)([.,;:!?]*)$', t_s)
                if m_tr and t_s.count(')') > t_s.count('('):
                    extra_p = min(len(m_tr.group(2)), t_s.count(')') - t_s.count('('))
                    t_s = m_tr.group(1) + m_tr.group(2)[extra_p:] + m_tr.group(3)
            if t_s.count('[') != t_s.count(']'):
                while t_s.startswith('[') and t_s.count('[') > t_s.count(']'):
                    t_s = t_s[1:]
                m_tr = re.match(r'^(.*?)(\]+)([.,;:!?]*)$', t_s)
                if m_tr and t_s.count(']') > t_s.count('['):
                    extra_p = min(len(m_tr.group(2)), t_s.count(']') - t_s.count('['))
                    t_s = m_tr.group(1) + m_tr.group(2)[extra_p:] + m_tr.group(3)
            syl['text'] = t_s
    return out_syls
