## What I noticed (nearest neighbours and coefficients)

**1. What happens to the error as k gets too small or too big?**

When k is very small (like 3), the error is high (about 7.7) because the model trusts just a few neighbours, and one unusual order can mislead it. When k is too big (like 31), the error rises a little again (about 7.1) because it averages in orders that are not really similar. The lowest error (about 6.97) was around k = 17.

**2. What do the three biggest coefficients tell us about delivery time?**

Heavy rain adds about 14 minutes compared with clear weather, ordinary rain adds about 6 minutes, and distance has a big effect too, since one standard step of distance adds about 11 minutes. So weather and distance matter most for how long a delivery takes.

**3: Why can Lasso set a coefficient to exactly zero while Ridge cannot?**

Lasso's penalty adds up the size of each coefficient, which pulls every weak clue toward zero with the same steady force, so a clue that helps very little gets pulled all the way to 0. Ridge's penalty uses the square of each coefficient, so the pull gets weaker as a coefficient gets smaller. Ridge makes weights tiny but never exactly zero. In our run, Lasso switched off 11 of the 30 clues.

**Question 4: Do the out-of-bag and practice-quiz scores agree, and why might the two importance rankings differ?**

The out-of-bag R2 and the practice-quiz R2 are close to each other, which means the forest is not just memorising its training orders. The two importance rankings can differ because impurity importance counts how often a clue was used to split the training data, while permutation importance checks how much the guess gets worse on unseen orders when that clue is shuffled. If two clues carry similar information, they can share credit differently in the two methods.

**Question 5: Which model won, did it meet the 30% target, and why can we trust the test result?**

Lasso won because it had the lowest cross-validation error (4.794), though Ridge, ElasticNet and plain linear regression were almost tied with it. On the test set its error was 4.914 minutes, against 14.750 for the baseline, which is a 66.7% reduction, so it clearly meets the 30% target. The test result can be trusted because the test set was not used to pick the model or the settings. It was used only once, after the choice was made.

**Question 6: Do errors grow with distance, how should the estimate be shown, and what are the model's limits?**

Yes, the error grows with distance: about 3.6 minutes for short orders, 4.2 for medium and 5.2 for long ones. So the app should not show one exact time. It is better to show a range, such as "45 to 55 minutes", and to make the range wider for long-distance orders. A typical estimate is off by about 5 minutes. The model is least reliable when the distance is missing (about 13.8 minutes off), because we then have to guess the strongest clue, and it is also weaker for long distances and in Pune (5.5 minutes). The prep_time_min and rider_load clues are used on the assumption that they are known when the estimate is shown.