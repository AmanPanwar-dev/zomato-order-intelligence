## What I noticed (nearest neighbours and coefficients)

**1. What happens to the error as k gets too small or too big?**

When k is very small (like 3), the error is high (about 7.7) because the model trusts just a few neighbours, and one unusual order can mislead it. When k is too big (like 31), the error rises a little again (about 7.1) because it averages in orders that are not really similar. The lowest error (about 6.97) was around k = 17.

**2. What do the three biggest coefficients tell us about delivery time?**

Heavy rain adds about 14 minutes compared with clear weather, ordinary rain adds about 6 minutes, and distance has a big effect too, since one standard step of distance adds about 11 minutes. So weather and distance matter most for how long a delivery takes.

**3: Why can Lasso set a coefficient to exactly zero while Ridge cannot?**

Lasso's penalty adds up the size of each coefficient, which pulls every weak clue toward zero with the same steady force, so a clue that helps very little gets pulled all the way to 0. Ridge's penalty uses the square of each coefficient, so the pull gets weaker as a coefficient gets smaller. Ridge makes weights tiny but never exactly zero. In our run, Lasso switched off 11 of the 30 clues.

**Question 4: Do the out-of-bag and practice-quiz scores agree, and why might the two importance rankings differ?**

The out-of-bag R2 and the practice-quiz R2 are close to each other, which means the forest is not just memorising its training orders. The two importance rankings can differ because impurity importance counts how often a clue was used to split the training data, while permutation importance checks how much the guess gets worse on unseen orders when that clue is shuffled. If two clues carry similar information, they can share credit differently in the two methods.